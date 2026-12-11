"""The user request a tool loop serves must stay in every tool-result prompt.

Regression for long tool loops on the persistent worker: the delta prompt for a
tool-result turn used to end with a generic "continue" line only, so after
several tool calls the model lost the user's question and re-sent an earlier
report from the transcript instead of answering it.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

plugin_dir = Path(__file__).resolve().parent.parent
if str(plugin_dir) not in sys.path:
    sys.path.insert(0, str(plugin_dir))

from prompt import (  # noqa: E402
    _format_delta_prompt,
    _format_messages_as_prompt,
    _latest_user_text,
)

QUESTION = "Is there any historical PO ledger data at all?"


def _history_with_tool_loop() -> list[dict]:
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Hide the menu and deploy."},
        {"role": "assistant", "content": "### Completion report\nMenu hidden and deployed."},
        {"role": "user", "content": QUESTION},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "function": {"name": "terminal", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "supply.db 108K"},
    ]


class TestToolLoopKeepsUserRequest(unittest.TestCase):
    def test_latest_user_text_picks_last_user_message(self):
        self.assertEqual(_latest_user_text(_history_with_tool_loop()), QUESTION)
        self.assertEqual(_latest_user_text([{"role": "assistant", "content": "x"}]), "")

    def test_delta_tool_prompt_restates_pending_request_after_results(self):
        history = _history_with_tool_loop()
        delta = history[-2:]  # assistant tool_call + tool result: no user message
        prompt = _format_delta_prompt(delta, pending_user_text=_latest_user_text(history))

        self.assertIn(QUESTION, prompt)
        # The request is the newest text the model reads, after the tool output.
        self.assertGreater(prompt.rindex(QUESTION), prompt.index("supply.db 108K"))
        self.assertIn("Do NOT repeat earlier reports", prompt)

    def test_delta_tool_prompt_without_pending_text_is_backward_compatible(self):
        delta = _history_with_tool_loop()[-2:]
        prompt = _format_delta_prompt(delta)
        self.assertNotIn("USER REQUEST THIS TOOL LOOP IS SERVING", prompt)
        self.assertIn("Continue the conversation from the latest tool result.", prompt)

    def test_full_tool_prompt_restates_pending_request_at_tail(self):
        prompt = _format_messages_as_prompt(_history_with_tool_loop())
        tail = prompt[prompt.index("### LATEST TOOL RESULTS RECEIVED."):]
        self.assertIn(QUESTION, tail)

    def test_full_tool_prompt_anchors_pending_request_above_transcript(self):
        prompt = _format_messages_as_prompt(_history_with_tool_loop())
        head = prompt[: prompt.index("Conversation transcript:")]
        self.assertIn("### ACTIVE OBJECTIVE:", head)
        self.assertIn(QUESTION, head)
        self.assertNotIn("Hide the menu and deploy.", head)

    def test_full_user_prompt_keeps_single_objective(self):
        history = _history_with_tool_loop()[:4]
        prompt = _format_messages_as_prompt(history)
        self.assertEqual(prompt.count("### ACTIVE OBJECTIVE:"), 1)
        self.assertIn("The user has submitted a new request", prompt)

    def test_user_turn_prompt_is_unchanged(self):
        history = _history_with_tool_loop()[:4]
        prompt = _format_delta_prompt(history[-1:], pending_user_text=QUESTION)
        self.assertNotIn("USER REQUEST THIS TOOL LOOP IS SERVING", prompt)
        self.assertEqual(prompt.count(QUESTION), 1)

    def test_compaction_summary_is_not_restated(self):
        padding = "x" * 20_000
        summary = (
            "[CONTEXT COMPACTION — REFERENCE ONLY] " + padding
            + "\n## User Messages (verbatim, newest first)\n> Fix the plugin\n"
            + "\n--- END OF CONTEXT SUMMARY — respond to the message below, not the summary above ---\n\n"
            + "[STILL IN PROGRESS — this is the active request, restated after the "
            + "compaction boundary because it was not finished yet. Continue it; do not start over.]\n"
            + "Fix the plugin"
        )
        history = [
            {"role": "user", "content": summary},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "terminal", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "patched"},
        ]
        self.assertEqual(_latest_user_text(history), "Fix the plugin")
        # Tool-result delta restatement strips the 20 KB summary boilerplate.
        prompt = _format_delta_prompt(history[-2:], pending_user_text=_latest_user_text(history))
        self.assertNotIn("CONTEXT COMPACTION", prompt)
        self.assertNotIn(padding[:40], prompt)
        self.assertIn("Fix the plugin", prompt)
        # Recovery-turn delta restatement also strips the summary boilerplate.
        recovery_msg = {
            "role": "user",
            "content": "You just executed tool calls but returned an empty response. Please process the tool results above and continue with the task.",
        }
        recovery_prompt = _format_delta_prompt([recovery_msg], pending_user_text=summary)
        self.assertNotIn(padding[:40], recovery_prompt)
        self.assertIn("Fix the plugin", recovery_prompt)
        # Full prompt ending on a compaction summary in multi-message history:
        # summary lives once in transcript; ACTIVE OBJECTIVE & tail restate only the live ask.
        multi = [
            {"role": "user", "content": "earlier turn"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": summary},
        ]
        full_multi = _format_messages_as_prompt(multi)
        head = full_multi[: full_multi.index("Conversation transcript:")]
        tail = full_multi[full_multi.index("### LATEST USER REQUEST"):]
        self.assertNotIn(padding[:40], head)
        self.assertIn("Fix the plugin", head)
        self.assertNotIn(padding[:40], tail)
        self.assertIn("Fix the plugin", tail)
        self.assertEqual(full_multi.count(padding), 1)
        # Primary user delivery in a delta never drops a user message starting
        # with [PRIOR CONTEXT even when no summary markers are present.
        raw_user_msg = "[PRIOR CONTEXT] Please check why my note had this prefix."
        primary_delta = _format_delta_prompt([{"role": "user", "content": raw_user_msg}])
        self.assertIn(raw_user_msg, primary_delta)
        # Multi-line quoted user request fallback preserves all consecutive > lines.
        multiline_summary = (
            "[CONTEXT COMPACTION]\n## User Messages (verbatim, newest first)\n"
            "> Line one\n> Line two\n\n## Next Section\n"
        )
        self.assertEqual(_latest_user_text([{"role": "user", "content": multiline_summary}]), "Line one\nLine two")

    def test_prior_context_message_without_markers_keeps_its_text_in_tool_turns(self):
        # A user message that merely starts with the prefix is not a compaction
        # summary: tool-result and full prompts must not restate nothing.
        raw = "[PRIOR CONTEXT] Please check why my note had this prefix."
        history = [
            {"role": "user", "content": raw},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "function": {"name": "terminal", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "supply.db 108K"},
        ]
        self.assertEqual(_latest_user_text(history), raw)

        delta = _format_delta_prompt(history[-2:], pending_user_text=_latest_user_text(history))
        self.assertIn(raw, delta)

        full = _format_messages_as_prompt(history)
        head = full[: full.index("Conversation transcript:")]
        self.assertIn("### ACTIVE OBJECTIVE:", head)
        self.assertIn(raw, head)

    def test_summary_extraction_spans_blank_lines_between_quoted_lines(self):
        summary = (
            "[CONTEXT COMPACTION]\n## User Messages (verbatim, newest first)\n"
            "> Fix the plugin\n\n> and rerun the tests\n\n## Next Section\n"
        )
        self.assertEqual(
            _latest_user_text([{"role": "user", "content": summary}]),
            "Fix the plugin\nand rerun the tests",
        )

    def test_unparseable_summary_falls_back_to_bounded_text(self):
        # A summary with markers but no extractable ask must not restate nothing.
        summary = "[CONTEXT COMPACTION] keep this ask\n--- END OF CONTEXT SUMMARY ---\n"
        self.assertIn("keep this ask", _latest_user_text([{"role": "user", "content": summary}]))


    def test_compaction_carrier_never_duplicates_summary_into_delta_or_objective(self):
        summary_body = "SUMMARY_FILLER_" + ("x" * 60000) + "_END_SUMMARY"
        kickoff = (
            "CONTEXT:\n" + ("background rule line\n" * 60)
            + "\nTASK:\nPort guarded Admin Promotions Show fixture"
        )
        carrier = (
            "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted into the summary below. "
            "This is a handoff from a previous context window.\n"
            + summary_body
            + "\n--- END OF CONTEXT SUMMARY — respond to the message below, not the summary above ---\n\n"
            + "[STILL IN PROGRESS — this is the active request, restated after the compaction boundary because it was not finished yet. Continue it; do not start over.]\n"
            + kickoff
        )
        history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": carrier},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
        latest = _latest_user_text(history)
        self.assertEqual(latest, kickoff)
        self.assertNotIn("SUMMARY_FILLER_", latest)

        delta = _format_delta_prompt(history[-2:], pending_user_text=latest)
        self.assertNotIn("SUMMARY_FILLER_", delta)
        self.assertNotIn("background rule line", delta)
        self.assertIn("Port guarded Admin Promotions Show fixture", delta)
        self.assertLess(len(delta), 2000)

        full = _format_messages_as_prompt(history)
        # Summary appears ONCE (in the transcript), never in objective or tail reminder.
        self.assertEqual(full.count("SUMMARY_FILLER_"), 1)
        head = full[: full.index("Conversation transcript:")]
        tail = full[full.index("### LATEST TOOL RESULTS RECEIVED."):]
        self.assertNotIn("SUMMARY_FILLER_", head)
        self.assertNotIn("SUMMARY_FILLER_", tail)
        self.assertIn("Port guarded Admin Promotions Show fixture", head)
        self.assertIn("Port guarded Admin Promotions Show fixture", tail)

    def test_standalone_compaction_and_lcm_summaries_are_skipped(self):
        standalone = (
            "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted into the summary below.\n"
            + ("old " * 5000)
        )
        lcm = "[Durable Summary (d2, node 347)]\n- old work summary"
        history = [
            {"role": "user", "content": QUESTION},
            {"role": "user", "content": standalone},
            {"role": "user", "content": lcm},
            {"role": "tool", "tool_call_id": "c1", "content": "done"},
        ]
        self.assertEqual(_latest_user_text(history), QUESTION)
        # Scaffolding with no real user turn before it yields no ask at all.
        self.assertEqual(_latest_user_text([{"role": "user", "content": standalone}]), "")
        self.assertEqual(_latest_user_text([{"role": "user", "content": lcm}]), "")
        full = _format_messages_as_prompt([{"role": "user", "content": standalone}])
        self.assertNotIn("### ACTIVE OBJECTIVE:", full)
        self.assertNotIn("### LATEST USER REQUEST TO ANSWER:", full)
        self.assertEqual(full.count("[CONTEXT COMPACTION — REFERENCE ONLY]"), 1)
        # An LCM summary as the newest user row keeps the real ask as the objective.
        lcm_history = [
            {"role": "user", "content": QUESTION},
            {"role": "assistant", "content": "working"},
            {"role": "user", "content": lcm},
        ]
        lcm_full = _format_messages_as_prompt(lcm_history)
        self.assertIn("### ACTIVE OBJECTIVE:", lcm_full)
        self.assertIn(QUESTION, lcm_full)
        self.assertEqual(lcm_full.count("- old work summary"), 1)

    def test_initial_subagent_kickoff_keeps_full_context_verbatim(self):
        kickoff = "CONTEXT:\nRule 1: never clone.\n\nTASK:\nPort widget"
        full = _format_messages_as_prompt([{"role": "user", "content": kickoff}])
        self.assertIn("Rule 1: never clone.", full)
        self.assertIn("Port widget", full)
        delta = _format_delta_prompt([{"role": "user", "content": kickoff}])
        self.assertIn("Rule 1: never clone.", delta)

    def test_user_quoting_compaction_tag_is_not_misclassified(self):
        quoted = "[CONTEXT COMPACTION — REFERENCE ONLY] — what does this header mean?"
        self.assertEqual(_latest_user_text([{"role": "user", "content": quoted}]), quoted)

    def test_large_internal_notification_is_bounded_in_tool_loop_delta(self):
        notif = (
            "[IMPORTANT: 2 background subagent delegations completed]\n"
            + ("detail line " * 3000)
            + "\n[INTERNAL NOTIFICATION — generated by the Hermes gateway, not written by a human user.]"
        )
        delta = _format_delta_prompt(
            [{"role": "tool", "tool_call_id": "c1", "content": "ok"}],
            pending_user_text=notif,
        )
        self.assertLess(len(delta), 4000)
        self.assertIn("full internal notification is already in the conversation above", delta)

    def _lcm_parts(self) -> str:
        return (
            "[Recent Summary (d0, node 1089)]\n## Context\n"
            + ("LCM_FILLER earlier work line\n" * 1500)
            + "[Expand for details: tool outputs and file listings]"
            + "\n\n---\n\n"
            + "[Session Arc Summary (d1, node 1090)]\n- older arc\n"
            + "[Expand for details: earlier sessions]"
        )

    def _assert_lcm_row_restates_only(self, row: str, ask: str) -> None:
        history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": row},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
        latest = _latest_user_text(history)
        self.assertEqual(latest, ask)

        delta = _format_delta_prompt(history[-2:], pending_user_text=latest)
        self.assertNotIn("LCM_FILLER", delta)
        self.assertIn(ask, delta)
        self.assertLess(len(delta), 2000)

        full = _format_messages_as_prompt(history)
        # The summary stays in the transcript once; objective and tail restate the ask only.
        self.assertEqual(full.count("[Recent Summary (d0, node 1089)]"), 1)
        head = full[: full.index("Conversation transcript:")]
        tail = full[full.index("### LATEST TOOL RESULTS RECEIVED."):]
        self.assertNotIn("LCM_FILLER", head)
        self.assertNotIn("LCM_FILLER", tail)
        self.assertIn(ask, tail)

    def test_lcm_preserved_objective_row_restates_only_the_objective(self):
        # LCM-X's real post-compaction row: preserved objective, then the summary parts.
        objective = "- Fix the release build and rerun the suite."
        row = (
            "[Current user objective preserved from compacted history]\n"
            + objective + "\n\n---\n\n" + self._lcm_parts()
        )
        self._assert_lcm_row_restates_only(row, objective)

    def test_lcm_summary_glued_to_real_ask_keeps_the_ask(self):
        # Hermes' role-alternation repair merges the summary row with the next
        # real user row ("summary\n\nask"); the ask must not be skipped as scaffolding.
        ask = "Now open the PR against main."
        self._assert_lcm_row_restates_only(self._lcm_parts() + "\n\n" + ask, ask)
        glued_after_objective = (
            "[Current user objective preserved from compacted history]\n- older objective"
            + "\n\n---\n\n" + self._lcm_parts() + "\n\n" + ask
        )
        self._assert_lcm_row_restates_only(glued_after_objective, ask)

    def test_pure_lcm_summary_parts_are_scaffolding(self):
        history = [
            {"role": "user", "content": QUESTION},
            {"role": "assistant", "content": "working"},
            {"role": "user", "content": self._lcm_parts()},
            {"role": "tool", "tool_call_id": "c1", "content": "done"},
        ]
        self.assertEqual(_latest_user_text(history), QUESTION)
        # Text that only quotes the objective header mid-message is a normal ask.
        quoted = "What does [Current user objective preserved from compacted history] mean?"
        self.assertEqual(_latest_user_text([{"role": "user", "content": quoted}]), quoted)


if __name__ == "__main__":
    unittest.main()
