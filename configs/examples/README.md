# aido configuration examples

Copy the settings you use from `aido-config.yaml` into `.aido/config.yaml` at your projects root or in a repository. Settings in the repository take precedence. Keep real host identities, contacts, and provider credentials in your private configuration.

Leave `platform.module` unset for a standalone installation. If you install a
platform package, set its import name there and use the environment variable
suffixes in `.env.example` with your chosen `platform.env_prefix`.

- `machine_profiles` assigns configured host IDs to `subscription` or `metered-api`. Runtime APIs use `personal-cli` for the subscription profile. `machine_host_aliases` maps retired IDs to their replacements. Set `AIDO_MACHINE_ID` or point `AIDO_MACHINE_ID_FILE` at a file containing the ID. An unlisted machine resolves to `unknown`.
- The Codex gateway requires `AI_PROVIDER_CODEX=azure`, `AZURE_OPENAI_BASE_URL`, `AZURE_OPENAI_API_KEY`, and a machine assigned to `metered-api`. See `.env.example` for the environment settings.
- `citation_contact_email` supplies the contact required by citation services such as Unpaywall. Set an address you control when needed. `AIDO_CITATION_CONTACT_EMAIL` takes precedence.
- `doppler_project` and `doppler_config` are optional. `DOPPLER_PROJECT` and `DOPPLER_CONFIG` take precedence.
- Set `canonical_resource_source.repository` to the local checkout path and `canonical_resource_source.ref` to the full Git branch or tag ref. Set `canonical_resource_source.expected_remote` to check the checkout's origin before reading it. For GitHub Actions sync, use an anonymously readable HTTPS Git URL and put the block in the `CANONICAL_RESOURCE_CONFIG` repository variable.
