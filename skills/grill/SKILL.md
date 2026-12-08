---
name: grill
description: Interview the project owner before any collection or training, to fix what the model is for, whose writing it learns, what data is allowed in and when to stop. Use at the start of a project, and again when the goal, audience or data source changes.
---

# Grill Skill

Training on the wrong data costs more than asking. Do not collect or train until the brief below is written and the owner has confirmed it.

## How to ask
- One question at a time, each with your recommended answer.
- First read what the project already says (`<project>/README.md`, an existing brief, current data) and ask only what is still open.
- Push on vague answers: ask for one example message that should be learned and one that should not.
- If two answers conflict, say so and have the owner choose.

## What to settle
1. **Purpose** — what the model does, for whom, and what a good reply looks like.
2. **Voice** — whose writing it should sound like: which people, group or community, and which it should not.
3. **Sources** — where data comes from, and why we may use it for training (`skills/data-collection`).
4. **Include** — language, topics, message length, tone mix, how recent.
5. **Exclude** — private matters, abuse, ads, bots, forwarded or copied text, the model's own earlier output.
6. **Enough** — how much data a round needs, and when more of the same kind stops being useful.
7. **Success** — the metric, who judges it, the latency limit, and who approves deployment.

## Output
Write `<project>/BRIEF.md` with one section per item, each include and exclude rule concrete enough that two people would filter the same message the same way. Show it to the owner and wait for confirmation. Then continue with `skills/define`.

## Rules
- Do not fill an unanswered item with your own guess; list it as open and stop before the stage that needs it.
- A changed brief is a new data version, not an edit to an old one.
