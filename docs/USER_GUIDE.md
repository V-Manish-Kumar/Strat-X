# STRAT-X coach and analyst guide

## Start a session

Run the [local setup](../README.md#phase-10-workspace). Open [the workspace](http://127.0.0.1:5173/). Select **Start scouting** to register or **Sign in** to use an existing account. The API controls registration, available roles and access. Visit **Settings** to check the current account, active dataset, service reasons and readiness. Choose a team and map and use **Open saved scope** to return to that selection.

The Command Center shows what the server can analyze. Check the source, version, sample size, scheduled date range and service coverage before drawing conclusions. The preview graphic on the public page and the screenshots in the documentation are synthetic. A missing corpus produces an unavailable state.

## Prepare for an opponent

1. Open **Opponent Scouting**. Choose an opponent, map, side and period. A limit of five series and a date cutoff answer different questions. Read the scope displayed in each view. Changing modules carries only supported filters.
2. Check map results, sample counts, metric definitions, observed patterns, comparison baselines, areas to investigate and recent series. Select a metric or **Inspect**. Use the supporting series and round links to review the evidence.
3. Open **Teams** to inspect a roster, tournament history and map results. Open **Players** to check historical team membership, game samples and performance. Use **Compare** to put two teams, two players, maps or periods side by side. Check the denominators before comparing rates.
4. In **Utility Intelligence**, choose an agent to scope the overview. An ability selection narrows the usage table and recurring origins. Check timing bins, sequences and the sample's limitations. A recorded activation says where the caster was. The feed does not confirm where the ability landed.
5. In **Operator Profiler**, use the team view for freeze-time position summaries or select a player for individual historical measures. **Tactical Maps** has a broader possession layer. See [the interpretation guide](TACTICAL_VISUALIZATION.md) before comparing the views.
6. **Match Intelligence** filters historical series by tournament, team and dates. Choose a match, a game and a round. Play, pause or step through recorded events. Event speed controls the pace of review. Gaps in telemetry remain gaps.

## Assess a prediction or source

**Predictive Intelligence** lists approved models. Select a supported model and give it an identifier appropriate to its target. Review the horizon, model record, validation metrics, probabilities, available contributions and warnings. Respect abstentions. Feature contributions describe a model's output and cannot establish causation.

**Knowledge Explorer** accepts a historical question or metric. Choose a retrieval method and inspect matching sources and evidence. Results depend on the configured index. Missing content stays unavailable.

## Review a workflow and report

1. From an analysis view, choose **Launch workflow**. Check team, map and side, choose a workflow type and edit the objective. Add the historical cutoff, player or second team if applicable. Authorized reviewers can request a checkpoint.
2. Start once. Follow the status, elapsed time, completed steps, recorded specialist activity and tool results. You can reopen a run from **Agent Workflows**. If the connection drops, the monitor tries to retrieve the missing history. A partial run requires review of the failed tasks and missing evidence.
3. Open verification, findings and any practice recommendations. Check supporting references, assumptions, limitations, alternatives and trade-offs. A permitted reviewer can approve, reject, request a revision or acknowledge the evidence. A checkpoint never replaces the coach's judgment.
4. Choose **Open report**. Check the version, scope, verification status and supporting evidence. The **Reports** library also creates a report directly from a team and optional map. Rename or confirm deletion only for your own work. Export JSON, Markdown or CSV metadata as permitted. Keep restricted material private.
5. Choose **Ask Coach** to prepare a follow-up with the available team and map context. Read the draft and send it explicitly. Open the linked run and check the response's references. If a context field is empty, a saved conversation may retain its previous selection.

## Delete AI Coach history

Open **AI Coach** and find **History**. Use the trash icon beside a chat and confirm **Delete conversation** to remove its messages. To remove all your saved chats, choose **Clear history**, then **Delete all chats**. This also covers older conversations outside the visible list. Choose **Cancel** or press Escape before confirming to keep your chats.

Deletion is permanent and works without a session AI key. Removing the open chat starts a blank conversation. Deleting a different chat keeps your current draft. Running workflows continue, and saved workflow records and reports may still contain questions or answers.

See the [single conversation confirmation](screenshots/command/coach-delete.png) or the [mobile clear history confirmation](screenshots/command/coach-clear.png). Both examples use synthetic chats.

## Navigation and recovery

Use Ctrl+K or Command+K to open search. Tab reaches links and actions. Escape closes dialogs. On smaller screens use **Open menu**. Use the data tables for keyboard access to graphics. Contrast, motion, chart tables and activity reminders are device preferences.

For missing results, check the filters, then the capability registry. A permission denial requires an authorized account. A failed connection can be retried. If the session expires, sign in again. Sign out on shared devices. The application provides historical review only.
