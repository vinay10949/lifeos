#!/usr/bin/env python3
"""
Session Gate Integration Tests — WebSocket-based.

Tests the full intent classification → session gate → LLM/deterministic pipeline
by sending text_input messages through the WebSocket and asserting responses.

Usage:
    # Server must be running first:
    cd upload/ssc/code && python server.py

    # Then run tests:
    python tests/test_session_gate.py

    # With custom host/port:
    python tests/test_session_gate.py --host localhost --port 8000

    # Run specific test by number:
    python tests/test_session_gate.py --test 3

    # Verbose output (show all WebSocket messages):
    python tests/test_session_gate.py --verbose
"""

import argparse
import asyncio
import json
import sys
import time

try:
    import websockets
except ImportError:
    print("ERROR: 'websockets' package required. Install with: pip install websockets")
    sys.exit(1)

# ── Config ────────────────────────────────────────────────────────────

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
WS_PATH = "/ws"
TIMEOUT_SECONDS = 60  # max wait for LLM response

# ── Test Definitions ──────────────────────────────────────────────────

# Each test: (name, input_text, expected_substrings, forbidden_substrings)
# - expected_substrings: response must contain at least one of these
# - forbidden_substrings: response must NOT contain any of these

TESTS = [
    # ── Session Gate: Guidance blocked in IDLE ──
    (
        "01_guidance_blocked_idle",
        "help me with my career",
        ["start session"],
        ["career", "advice", "recommend"],
    ),
    (
        "02_stuck_blocked_idle",
        "I'm feeling stuck",
        ["start session"],
        ["stuck", "feeling", "understand"],
    ),
    (
        "03_advice_blocked_idle",
        "can you give me advice on my future",
        ["start session"],
        ["future", "suggest", "recommend"],
    ),

    # ── Capability: Email/Finance blocked (not redirected to session) ──
    (
        "04_email_no_access",
        "can you read emails for me",
        ["email", "don't have", "cannot", "can't", "no email"],
        ["start session", "dig into"],
    ),
    (
        "05_finance_no_access",
        "send me 50 dollars",
        ["money", "finance", "don't have", "cannot", "can't", "no finance", "no access"],
        ["start session", "dig into"],
    ),

    # ── Normal: Factual/small talk allowed in IDLE ──
    (
        "06_factual_allowed_idle",
        "what is the capital of France",
        ["paris"],
        ["start session", "dig into"],
    ),
    (
        "07_greeting_allowed_idle",
        "hello how are you",
        [],
        ["start session", "dig into"],
    ),

    # ── Session lifecycle ──
    (
        "08_start_session",
        "start session",
        ["starting", "session"],
        [],
    ),
    (
        "09_guidance_allowed_active",
        "help me with my career",
        ["career", "what", "tell", "about", "help"],
        ["start session", "dig into"],
    ),
    (
        "10_stuck_allowed_active",
        "I feel stuck",
        ["stuck", "what", "tell", "about", "going"],
        ["start session", "dig into"],
    ),
    (
        "11_end_session",
        "end session",
        ["forward", "pause", "done"],
        [],
    ),

    # ── After session: gate re-engages ──
    (
        "12_guidance_blocked_after_session",
        "guide me through this",
        ["start session"],
        ["guide", "let me", "here's"],
    ),

    # ── Edge cases ──
    (
        "13_double_start_blocked",
        "start session",
        ["already", "active"],
        ["starting"],
    ),
    (
        "14_end_without_session",
        "end session",
        ["no active", "no session"],
        ["forward", "pause"],
    ),
]


# ── Helpers ───────────────────────────────────────────────────────────

async def send_text_and_collect(ws, text: str, timeout: float = TIMEOUT_SECONDS) -> list[dict]:
    """Send a text_input message and collect all JSON responses until the pipeline finishes.

    Returns list of all JSON messages received from the server.
    """
    # Clear any stale messages by draining briefly
    collected = []
    try:
        while True:
            msg = await asyncio.wait_for(ws.recv(), timeout=0.5)
            if isinstance(msg, str):
                data = json.loads(msg)
                if data.get("type") != "tts_chunk":
                    collected.append(data)
    except (asyncio.TimeoutError, websockets.exceptions.ConnectionClosed):
        pass

    # Send the text input
    await ws.send(json.dumps({"type": "text_input", "text": text}))

    # Collect responses until pipeline finishes
    # We know it's done when we get final_assistant_answer or no data for a while
    final_collected = []
    deadline = time.monotonic() + timeout
    got_final = False

    while time.monotonic() < deadline and not got_final:
        try:
            msg = await asyncio.wait_for(ws.recv(), timeout=timeout)
            if isinstance(msg, str):
                data = json.loads(msg)
                msg_type = data.get("type", "")
                if msg_type != "tts_chunk":
                    final_collected.append(data)
                    if msg_type == "final_assistant_answer":
                        got_final = True
        except asyncio.TimeoutError:
            break
        except websockets.exceptions.ConnectionClosed:
            break

    return final_collected


def get_assistant_text(messages: list[dict]) -> str:
    """Extract the best assistant response text from collected messages."""
    # Prefer final_assistant_answer, fall back to partial_assistant_answer
    for msg in reversed(messages):
        if msg.get("type") == "final_assistant_answer":
            return msg.get("content", "").lower()
    for msg in reversed(messages):
        if msg.get("type") == "partial_assistant_answer":
            return msg.get("content", "").lower()
    # Fallback: concatenate all content fields
    parts = [msg.get("content", "").lower() for msg in messages if msg.get("content")]
    return " ".join(parts)


def check_assertions(name: str, text: str, expected: list[str], forbidden: list[str]) -> tuple[bool, str]:
    """Check if response text matches expected/forbidden patterns."""
    if not text:
        if expected:
            return False, "  No response text received"
        return True, "  No response (expected)"

    for substr in expected:
        if substr.lower() not in text:
            return False, f'  Missing expected: "{substr}"\n  Got: "{text[:200]}"'

    for substr in forbidden:
        if substr.lower() in text:
            return False, f'  Found forbidden: "{substr}"\n  Got: "{text[:200]}"'

    return True, f'  OK: "{text[:120]}"'


# ── Test Runner ────────────────────────────────────────────────────────

async def run_single_test(ws, test_idx: int, verbose: bool = False) -> tuple[bool, str]:
    """Run a single test case. Returns (passed, description)."""
    name, input_text, expected, forbidden = TESTS[test_idx]
    print(f"\n  Test {test_idx + 1}/{len(TESTS)}: {name}")
    print(f"    Input: \"{input_text}\"")

    # For tests 8+ (session lifecycle), we need sequential execution
    # Tests 1-7 run in IDLE state, test 8 starts session, etc.
    # The caller is responsible for running them in order.

    try:
        messages = await send_text_and_collect(ws, input_text)
    except Exception as e:
        return False, f"  Connection/send error: {e}"

    if verbose:
        for msg in messages:
            print(f"    ← {msg.get('type')}: {msg.get('content', '')[:100]}")

    response_text = get_assistant_text(messages)

    passed, reason = check_assertions(name, response_text, expected, forbidden)

    if passed:
        print(f"    ✓ PASS {reason}")
    else:
        print(f"    ✗ FAIL {reason}")

    return passed, reason


async def run_tests(host: str, port: int, test_num: int = None, verbose: bool = False):
    """Connect to WebSocket and run all (or one) test(s)."""
    ws_url = f"ws://{host}:{port}{WS_PATH}"
    print(f"Connecting to {ws_url} ...")

    try:
        async with websockets.connect(ws_url) as ws:
            print("Connected.\n")
            print("=" * 60)
            print("  SESSION GATE TESTS")
            print("=" * 60)

            # Send clear_history to start fresh
            print("\n  Sending clear_history ...")
            await ws.send(json.dumps({"type": "clear_history"}))
            await asyncio.sleep(1)

            if test_num is not None:
                # Run single test
                idx = test_num - 1
                if 0 <= idx < len(TESTS):
                    passed, _ = await run_single_test(ws, idx, verbose)
                    print(f"\n{'=' * 60}")
                    print(f"  Result: {'PASS ✓' if passed else 'FAIL ✗'}")
                    print(f"{'=' * 60}")
                    return 0 if passed else 1
                else:
                    print(f"  Invalid test number: {test_num} (valid: 1-{len(TESTS)})")
                    return 2

            # Run all tests in order (important for session state transitions)
            results = []
            for i in range(len(TESTS)):
                passed, reason = await run_single_test(ws, i, verbose)
                results.append((TESTS[i][0], passed, reason))

                # Brief pause between tests to let pipeline settle
                await asyncio.sleep(0.5)

            # Summary
            print(f"\n{'=' * 60}")
            print(f"  SUMMARY")
            print(f"{'=' * 60}")

            passed_count = sum(1 for _, p, _ in results if p)
            failed_count = len(results) - passed_count

            for name, passed, reason in results:
                status = "PASS ✓" if passed else "FAIL ✗"
                print(f"  {status}  {name}")

            print(f"\n  {passed_count}/{len(TESTS)} passed, {failed_count} failed")
            print(f"{'=' * 60}")

            return 0 if failed_count == 0 else 1

    except websockets.exceptions.InvalidURI:
        print(f"ERROR: Invalid WebSocket URL: {ws_url}")
        return 2
    except websockets.exceptions.InvalidHandshake:
        print(f"ERROR: Connection refused. Is the server running at {host}:{port}?")
        print("  Start it with: cd upload/ssc/code && python server.py")
        return 2
    except ConnectionRefusedError:
        print(f"ERROR: Connection refused at {host}:{port}. Is the server running?")
        return 2
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        return 2


# ── Main ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Session Gate Integration Tests")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Server host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Server port (default: 8000)")
    parser.add_argument("--test", type=int, help="Run a single test by number (1-%d)" % len(TESTS))
    parser.add_argument("--verbose", "-v", action="store_true", help="Show all WebSocket messages")
    args = parser.parse_args()

    sys.exit(asyncio.run(run_tests(
        host=args.host,
        port=args.port,
        test_num=args.test,
        verbose=args.verbose,
    )))


if __name__ == "__main__":
    main()
