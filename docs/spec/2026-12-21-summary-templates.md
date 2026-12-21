# Summary templates

**Status:** design approved by the owner on 2026-12-21 ([#10](https://github.com/yastcher/tapeback/issues/10)).

The same recording can need a standup recap or a customer recap. The owner chose
to keep the note's structure: change what the brief focuses on, not the fields,
headings, action items, or decisions. No selection means the existing summary.

The CLI already rewrites a saved note (`src/tapeback/cli.py:229`), and the
processing pipeline uses the same summarizer (`src/tapeback/pipeline.py:480`).
Select `default`, `standup`, `customer-sync`, or `project-update` with
`--template`; `TAPEBACK_SUMMARY_TEMPLATE` sets the default for automatic and
manual summaries. `--template-file` selects a UTF-8 text file for one run.
For automatic summaries, select `custom` and set `TAPEBACK_SUMMARY_TEMPLATE_FILE`.
An explicit choice overrides the configured template; the two flags cannot be
combined. A custom file supplies instructions, not a new settings format or a
Markdown renderer.

The summary keeps the meeting's language (ADR-013), reads settings by ADR-014
and uses the existing text masking boundary (ADR-009).

```gherkin
Feature: Select what a meeting summary focuses on

  Scenario: Re-summarize a meeting as a standup
    Given a saved note with a summary and a transcript
    When I run "tapeback summarize NOTE --template standup"
    Then the brief focuses on completed work, planned work, and blockers
    And the new summary replaces the old one without changing the transcript or metadata

  Scenario: Pick a default for automatic summaries
    Given TAPEBACK_SUMMARY_TEMPLATE is project-update
    When tapeback processes a recording
    Then it asks for progress, upcoming milestones, and risks
    And a one-off --template default still gives the usual summary

  Scenario: Keep custom instructions on a retry
    Given a custom file and transcript with information that PII masking recognizes
    When the first response is not JSON or the primary provider fails
    Then each request uses the same masked instructions and transcript
    And the parsed summary restores the real values locally

  Scenario: Reject an unusable custom file
    Given the custom instructions file is missing or invalid
    When I ask to summarize a meeting
    Then no request is sent
    And a manual run leaves the old note alone, while an automatic run keeps the transcript

  Scenario: Preview what a custom template sends
    Given PII masking is on and a name or address appears in the custom instructions
    When I run "tapeback summarize NOTE --template-file FILE --show-masked"
    Then stdout shows the masked transcript and a separate labeled block of masked instructions
    And both use the same placeholders as a real request, but no request is sent
    And a missing or unreadable instructions file is reported as an error

  Scenario: A provider repeats an unparsable reply
    Given a provider returns an unparsable reply on both attempts
    When I ask for a summary with any template
    Then the failure reports only the length of the last reply
    And neither the terminal nor the failure cause carries the reply itself
```
