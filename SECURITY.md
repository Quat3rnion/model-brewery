# Security policy

## Report a vulnerability

Report a vulnerability in private. On the GitHub repository, open the **Security** tab and select **Report a vulnerability**. Do not open a public issue or pull request for it.

Include the commit that you tested, the steps to reproduce, and the effect. Remove tokens, keys, private paths, and host addresses from your report.

## Supported versions

Only the `main` branch and the newest release are supported.

## By design

The operator is trusted. The following behavior is not a vulnerability:

- The controller has no login on its loopback listener.
- The optional HTTPS gateway for LAN and tailnet access does not ask for a login. Each client on an allowed network has controller operator permissions.
- The MCP endpoint at `/mcp` has no separate token. It uses the same access checks as the workbench.
- A client with direct workbench access can call the publish approval endpoint without the web page. The controller has no separate operator identity.

Some operator routes need an operator bearer token. A way around that token is a vulnerability. A way past the gateway checks of the client network, `Host`, or `Origin` is also a vulnerability.

Do not expose the controller on a public interface. Allow only trusted client networks on the gateway. See [Run the controller](OPERATOR.md#run-the-controller) and [MCP for weight-space work](OPERATOR.md#mcp-for-weight-space-work).

## What is of interest

- Model files and other inputs that cause code execution, memory errors, or access outside their directory.
- Worker replies that the controller accepts without the necessary checks.
- Paths that leave the model directories or the worker directories that the operator configured.
- Secrets that appear in logs, API replies, job records, or published artifacts. Examples are access tokens, provider API keys, and SSH keys.
- An MCP client or a hosted agent that can do an operator-only action, for example a publish approval.
