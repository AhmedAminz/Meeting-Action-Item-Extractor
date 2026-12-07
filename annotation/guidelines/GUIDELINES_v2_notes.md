# Annotation decisions added to the original guidelines

1. NON_ACTION: record only hard negatives (things that look like actions). Assignee and deadline stay unknown.
2. An assignment by someone with authority, with no objection, is COMMITTED. Say so in the notes.
3. An action is work carried out after the exchange. Design opinions, design decisions and meeting logistics are NON_ACTION.
4. assignee: participant_ids[], global_ids[], roles[], names[], type (INDIVIDUAL/GROUP/UNKNOWN), status (EXPLICIT/INFERRED/UNKNOWN).
5. evidence[]: utterance_id, speaker_id, da_id (replaces evidence_utterance_ids).
6. Utterance IDs are time-sorted dialogue acts per meeting (see transcripts/).
7. Use global_ids to follow a person across meetings. Speaker letters can change between meetings.
8. needs_review is true or false.
9. task_text: cleaned up, no added details.
10. Deadline only when the conversation ties it to the task.
11. Changed plans: annotate the final state and cite both moments.
12. Conditional commitments: needs_review.
