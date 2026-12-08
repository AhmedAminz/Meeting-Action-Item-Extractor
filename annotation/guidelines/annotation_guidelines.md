# Annotation Guidelines — Meeting Action Item Extraction (v1.0)

These guidelines unify the core project principles and the refined decisions from [`GUIDELINES_v2_notes.md`](GUIDELINES_v2_notes.md) into a single standalone specification for creating curated gold annotations.

---

## 1. Core Principles

1. **Transcript Is Ground Truth:** Always decide from what is actually spoken in `data/processed/transcripts/<meeting_id>.json`. Existing AMI `<actions>` summaries and `summlink` pointers (`data/processed/candidates/<meeting_id>.json`) are **silver hints only**—never copy them blindly or treat missed candidates as absence of actions.
2. **Never Fabricate:** Leave uncertain or missing fields as `UNKNOWN` / `null`. Do not invent tasks, assignees, spoken names, or calendar dates that are unsupported by the transcript and meeting metadata.
3. **Preserve Conversational Traceability:** Every annotated item must link directly to the utterance(s) supporting the task, commitment status, assignee, deadline, and any later modification.
4. **Separate Silver Proposals from Curated Gold Data:** Store raw/heuristic proposals under `annotation/*/claude_proposals/` or `ai_proposed/`. Only transcript-grounded, curated records belong in `reviewed_annotations/` or `gold/`.

---

## 2. What Counts as an Action Item?

An **action item** is a **post-exchange task**: concrete work to be carried out *after* the conversational exchange (typically after the current meeting, or during an explicit break/follow-up phase).

An item does **not** qualify as `COMMITTED` or `PROPOSED` (and, when tricky/deceptive, should be recorded as a `NON_ACTION` hard negative) if it is:
- **In-meeting activity** executed immediately during the meeting (e.g., *"who would like to go first drawing on the whiteboard?"*, *"I'm trying to incorporate the logo into the Play-Doh now"*).
- **Immediate meeting logistics** handled on the spot (e.g., *"Could you plug me in?"*, *"Oh I have to record who's here"*).
- **Design opinions or preferences** without a concrete work deliverable (e.g., *"Maybe we could think about making it more streamlined"*).
- **Design decisions** settling *what the product will have/do* rather than *someone doing work* (e.g., *"Let's use three control categories"* or *"Let's put the slogan on the casing"*).

---

## 3. Action Status Classification (`action_status`)

### 3.1 `COMMITTED`
Use `COMMITTED` when an actionable future task has an established commitment by the end of the relevant discussion:
- **Self-commitment / accepted offer:** A speaker commits (*"I'll put the minutes into the project documents folder"*) or offers and receives acceptance.
- **Assigned & accepted:** Someone assigns a task and the assignee agrees verbally (*"Yep"*, *"Okay"*, *"Sure"*).
- **Authority rule (no objection):** Someone with coordinating authority (typically the Project Manager) explicitly assigns a task to a participant/role and there is **no objection** from the assignee or group, even without a verbal reply.
  - *Required note:* Mention this in `uncertainty_notes` (e.g., `"Assigned by the PM with no verbal reply and no objection."`).

### 3.2 `PROPOSED`
Use `PROPOSED` when an actionable future task is suggested, offered, deferred, or raised without an established commitment:
- **Open suggestion / unconfirmed idea:** *"I suggest we look at speech recognition later"* when no one accepts ownership of concrete work.
- **Unaccepted offer:** *"I could check back on that for you"* followed by topic shift without acceptance.
- **Ownerless future issue:** *"You may have to think about infra-red line of sight later in the process"* with no volunteer or assignment.
- **Conditional commitment:** Commitments framed with unresolved conditions (*"If we drop rubber, I'll look up plastic costs"*). Set `needs_review: true` and explain the condition in `uncertainty_notes`.

### 3.3 `NON_ACTION` (Hard Negatives Only)
Do **not** annotate ordinary chit-chat or routine dialogue as `NON_ACTION`. Record `NON_ACTION` **only for hard negatives**—utterances that look superficially like action items (contain imperatives, role mentions, future tense, *"will"*, *"could"*, *"let's"*, or AMI dialogue acts like `sug`/`off`) but fail the action-item criteria in Section 2:
- In-meeting exercises or immediate logistics.
- Design opinions or product decisions mistaken for tasks.
- Proposals explicitly **dropped or superseded** during the meeting because someone else covers them or the plan changes (when dropped cleanly before commitment).

**Mandatory rule for `NON_ACTION`:** Set `assignee.type = "UNKNOWN"`, `assignee.status = "UNKNOWN"`, all assignee arrays to `[]`, `deadline.status = "UNKNOWN"`, `deadline.raw_text = null`, and `deadline.normalized_date = null`. Record the reason in `uncertainty_notes` starting with `"Hard negative: ..."`.

---

## 4. Task Description (`task_text`)

1. **Cleaned up, no added details:** Strip speech disfluencies (*"um"*, *"uh"*, *"you know"*, false starts/stutters) and express as a concise verb phrase (e.g., `"Work on the technical functions of the remote"`), preserving original wording and exact scope. Never add unstated details or summarize beyond what was said.
2. **One task per record:** Split separate deliverables assigned to different people or representing independent work into distinct `action_id`s (e.g., PM assigning separate prep work to ID, UI, and ME gets 3 records).
3. **Merge elaborations into one task:** If later turns refine the same task (e.g., *"add length, width and height to the final report"*), keep **one** record covering the full task and include the follow-up utterances in `evidence`.
4. **Changed / superseded plans:** Annotate only the **final committed state**, cite **both** the earlier and updated utterances in `evidence`, and document the change in `uncertainty_notes`.

---

## 5. Assignee Identification (`assignee`)

Schema fields:
```json
"assignee": {
  "participant_ids": ["A"],
  "global_ids": ["MEE006"],
  "roles": ["Industrial Designer"],
  "names": ["David"],
  "type": "INDIVIDUAL",
  "status": "EXPLICIT"
}
```

- **`participant_ids`:** Meeting-local speaker letter(s) (`A`, `B`, `C`, `D`) sorted in `participant_ids` matching `roles`/`global_ids` index-for-index. (Note: speaker letters can swap across meetings in the same series!)
- **`global_ids`:** Corpus participant ID(s) from the transcript `participant` field (e.g., `MEE006`) so identities stay consistent across meetings.
- **`roles`:** Normalized full AMI role titles when applicable:
  - `PM` → `"Project Manager"`
  - `ID` → `"Industrial Designer"`
  - `UI` → `"User Interface Designer"`
  - `ME` → `"Marketing Expert"`
- **`names`:** Include spoken names **only** when mentioned in the transcript (or reliably verified from an earlier meeting of the exact same `global_id` participant if tracking across a series); otherwise leave `names: []`. Never invent names.
- **`type`:**
  - `INDIVIDUAL`: Exactly 1 participant (`len(participant_ids) == 1`).
  - `GROUP`: 2 or more participants (`len(participant_ids) >= 2`), e.g., *"the designers"* → `["A", "C"]`.
  - `UNKNOWN`: No identifiable owner (or `NON_ACTION`). All 4 arrays must be `[]`.
- **`status`:**
  - `EXPLICIT`: Assignee directly named by role, name, or unambiguous first/second-person pronoun (*"I'll..."*, *"you're gonna..."* addressed directly to one role/person).
  - `INFERRED`: Owner resolved indirectly from discourse context, multi-party pronouns (*"you guys"*, *"we"*), or topic ownership—not named unambiguously in the assignment turn.
  - `UNKNOWN`: No owner can be identified (must match `type: "UNKNOWN"`).

---

## 6. Deadline Extraction & Normalization (`deadline`)

```json
"deadline": {
  "raw_text": "in the thirty minutes after lunch",
  "normalized_date": "2004-12-13",
  "status": "EXPLICIT"
}
```

### 6.1 Inclusion Rule
Extract a deadline **only when the conversation ties the time expression to completing or working on the task**. Ignore incidental meeting-scheduling remarks unrelated to the task deliverable.

### 6.2 `raw_text`
Copy the exact minimal temporal phrase from the transcript (e.g., `"by Friday"`, `"inbetween now and then"`, `"as soon as possible"`, `"later on in the process"`). Preserve spoken phrasing rather than rewriting.

### 6.3 `status` (`EXPLICIT` vs. `INFERRED` vs. `UNKNOWN`)
- **`EXPLICIT`:** The temporal bound is stated inside the task utterance itself or directly linked anaphorically by the assignment clause (e.g., *"by next Thursday"*, *"inbetween now and then"* immediately referencing *"the next meeting's gonna be in thirty minutes"*).
- **`INFERRED`:** The deadline is established by surrounding meeting schedule context without being directly attached inside the task assignment clause (e.g., a separate earlier turn notes *"the next meeting is in thirty minutes"* and a later turn assigns break work *"Play-doh time"*).
- **`UNKNOWN`:** No deadline tied to the task (`raw_text: null`, `normalized_date: null`).

### 6.4 `normalized_date`
- Format strictly as ISO `YYYY-MM-DD` **only when a specific calendar day is deterministically grounded** by the transcript's `date` metadata (note: AMI `transcripts/*.json` stores `date` as `DD-MM-YY`, e.g., `"13-12-04"` → `"2004-12-13"`).
  - Concrete same-day work windows before the next session (e.g., `"in thirty minutes"`, `"after lunch"` on a single-day scenario meeting) resolve to the meeting's ISO date (`"2004-12-13"`), recognizing that date-only normalization does not encode clock time.
- Keep `normalized_date: null` whenever:
  - The expression is open-ended or non-calendar (*"as soon as possible"*, *"later on in the process"*, *"soon"*).
  - The timeframe spans an unanchored multi-day range (*"sometime next week"*, *"next month"* without a specific day).
  - Meeting `date` metadata is missing.

---

## 7. Evidence Linking (`evidence`)

Utterance IDs (`U0001`, `U0002`, ...) come from time-sorted dialogue acts in `data/processed/transcripts/<meeting_id>.json`.

For every annotated record, include all utterances required to verify:
1. What the task is (`task_text`),
2. Who is responsible (`assignee`),
3. When it is due (`deadline`, if any),
4. Whether commitment occurred (`COMMITTED` acceptance/assignment vs. `PROPOSED` non-acceptance vs. `NON_ACTION` context).

Sort `evidence` chronologically by `utterance_id` and record `{ "utterance_id", "speaker_id", "da_id" }` verbatim from the transcript JSON.

---

## 8. Review & Quality Flags

- Set `needs_review: true` whenever any boundary judgment is debatable: `PROPOSED` vs. `COMMITTED` borderline cases, `PROPOSED` vs. `NON_ACTION` design-discussion lookalikes, conditional commitments, ambiguous `GROUP` scope, or authority-rule silence edge cases.
- Explain every `needs_review: true`, authority-rule decision, missing AMI candidate link, changed plan, and hard negative in `uncertainty_notes`.

---

## 9. Pilot Protocol (From-Scratch 3 Meetings)

To establish inter-step consistency across AMI recording sites, meeting phases, and NE coverage before running Claude-assisted batch pre-annotation:

1. **Selected 3 cross-series pilot meetings** (all `seen_type = "training"`, spanning `IS`, `ES`, and `TS` sites, phases `a`/`b`/`c`, with full `namedEntities` coverage and avoiding the archived `ES2002` reference set):
   - **`TS3005a`** (`641` utterances, `3` AMI `<actions>`, phase `a` kick-off)
   - **`IS1003b`** (`693` utterances, `2` AMI `<actions>`, phase `b` functional design)
   - **`ES2007c`** (`881` utterances, `4` AMI `<actions>`, phase `c` conceptual design)
2. **Blind pass first:** Read the transcript JSON directly and produce initial annotations under `annotation/pilot/human_annotations/<meeting_id>.json` **before** inspecting `data/processed/candidates/<meeting_id>.json`.
3. **Candidate reconciliation:** Compare against `candidates/<meeting_id>.json` to check for missed items or silver-summary false positives, keeping transcript truth decisive.
4. **Validate:** Run `python3 scripts/validate_annotations.py` on all pilot JSONs.
5. **Refine & lock:** Record any edge cases or guideline updates before moving to Phase 3 (`claude_proposals/` -> `human_reviewed/` -> `gold/`).
