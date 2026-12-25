# Model Brewery

Project skills are in `.opencode/skills/`. Load by ID:

- `brewery-agent-operator`: run the controller (discover, submit, events, wait, cancel).
- `brewery-weight-space`: weight-space work through MCP.
- `brewery-calibration-benchmarks`: benchmarks, scorecards, calibration reports.
- `brewery-release-qualification`: release evidence and operator conversion CLIs.

The workbench is not release-qualified. Do not claim otherwise.

## Delivery

If you have a local workbench, deploy verified changes to it as part of delivery.
Do not wait for a separate deploy request. Preserve active jobs, models and
worker settings, and check the changed feature on the running service before
reporting it live.

## Project rules

- Release the controller, dispatcher, workers and engine together.
- `api/openapi.json` is the API contract. Generate types from it; do not edit
  generated types.
- Make every operational worker setting editable in the web app, or list it
  there with the reason why it is not editable.
- Loopback, the gateway and `/mcp` have no login by design. See `SECURITY.md`.
- Tests must run without the private paths of any host.
- Verify with `./check` (`./check --fast` for the quick part).
- This repository is public. Keep host names, IP addresses, home paths, e-mail
  addresses and tokens out of new content.

## References

- Before you change code or open a pull request, read `CONTRIBUTING.md`: setup,
  tests, coverage floors, commits and versions.
- Before you change the web interface, read `DESIGN.md`.
- Before you run or change the controller, workers or jobs, read the matching
  section of `OPERATOR.md`.
