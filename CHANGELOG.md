# Changelog

Notable user-visible changes are recorded here, following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- Command-line research, development, review, and bug-fix workflows built on LangGraph.
- Run progress inspection, pause and resume controls, and saved snapshots.
- Offline document stub generation, document-contract validation, and backend configuration inspection.
- Configurable CLI and API backend adapters.
- Source installation instructions, contribution guidance, private security reporting guidance, and a community code of conduct.
- Wheel builds include the research presets, citation validator, and pre-built editor static assets; video extras remain optional.

### Fixed

- Installed database migrations resolve packaged migration resources without requiring a repository configuration file.
- Package metadata includes the repository README as its description.

### Known limitations

- Substrate provisioning and live analyzer storage still require an optional external integration.
- Metered backend authorization and the full development environment still depend on machine-specific setup.
- Complete standalone model workflows and production database setup have not been verified.
