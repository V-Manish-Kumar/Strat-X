# STRAT-X Project Vision

## Product vision

Give professional VALORANT coaches a trustworthy, explainable way to turn permitted historical match data into scouting evidence and preparation options. STRAT-X should augment human coaching judgment rather than make unsupported tactical claims.

## Target users

- Professional and academy team coaches preparing for opponents.
- Analysts organizing historical rounds and reviewing tactical tendencies.
- Teams that need reproducible evidence trails for internal scouting reports.

## User problems

- Opponent review can require extensive manual review of historical matches.
- Statistical signals, tactical context, and supporting evidence can be fragmented.
- Recommendations without traceable evidence are difficult to evaluate or trust.

## Proposed solution and core use cases

After data access and schema validation, the platform is intended to organize historical match evidence, support deterministic tactical analysis, help compare attack and defense tendencies, inspect map control and rotations, and prepare explainable scouting summaries. Future users may explore utility timing/placement, operator behavior, historical round reconstructions, anomalies, and predictive scenarios where the data supports them.

## Product differentiation

- Designed as a decision-support workflow, not a generic chatbot or undifferentiated statistics dashboard.
- Deterministic analytical tools own numerical calculations; predictive models own prediction tasks.
- Any LLM-assisted explanations or recommendations must link back to retrieved, auditable evidence and disclose uncertainty.
- Real dataset structure, permitted use, and analytical validity are prerequisites—not assumptions.

## Long-term capabilities

Historical scouting, tactical pattern recognition, utility and operator analysis, interactive visualizations, explainable predictions, evidence retrieval, automated reports, natural-language data exploration, and multi-agent analytical workflows are roadmap goals only.

## Non-goals

- Unauthorized real-time competitive assistance or live-game advantage.
- Fabricating match events, schema fields, performance measures, or tactical conclusions.
- Replacing coach judgment or presenting correlation as causation.
- Implementing any later roadmap phase without explicit approval.

## Responsible AI principles

- Ground generated analysis in cited, verified evidence and expose provenance.
- Use deterministic calculations for statistics and suitable validated models for predictions.
- Communicate uncertainty, data limitations, and model limitations.
- Require human review before tactical recommendations are adopted.
- Protect credentials and restricted data; confirm data usage permissions before ingestion.