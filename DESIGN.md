# STRAT-X

The red blade and cyan fin form the STRAT-X mark. Use the flat silhouette at small sizes. An original pilot portrait and an assembling X introduce the product. The Command Center pairs a wide crop with custom lettering. The rest of the workspace uses quieter labels, stable numbers and a moving navigation highlight.

See the [Command Center mockup](docs/screenshots/command/mockup.png), [implemented screen](docs/screenshots/command/dashboard-1440.png) and [motion walkthrough](docs/screenshots/command/STRAT-X.mp4). The screenshots use synthetic records. [Implementation and validation](docs/COMMAND_CENTER.md) covers the chart encodings, scope and device checks.

Use [the product brief](PRODUCT.md) and [the design system](docs/DESIGN_SYSTEM.md) together. Base controls and accessibility defaults live in `frontend/src/styles.css`, `identity.css` and `workspace.css`. The shared palette and entry screens live in `flight.css`. The dashboard, coverage selector and density view load their own styles with the corresponding routes.

For a public landing page or a showcase, explore the composition in a mockup first and reproduce the approved direction with responsive code. In the analysis workspace, start from the API shape and build the interaction in code. Every figure needs its scope, and a staff member must be able to trace a finding to its supporting evidence.

Review [the captured screens](docs/PHASE_10_REPORT.md#screenshots) at desktop and narrow widths after changes. Screenshots contain synthetic test records. The decorative layer diagram on the public page illustrates the workflow and carries no match data.
