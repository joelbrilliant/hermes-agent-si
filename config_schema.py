"""Dashboard config panel for the agent-si memory provider (Desktop, Capabilities, Tools, Memory). Loaded by path,
never imported as a package, so it imports only Hermes' pure-data schema module. storage=STORAGE_FLAT_JSON means
Hermes itself reads and writes $HERMES_HOME/agent-si/config.json for this panel; settings.py points the setup
wizard, the provider and the CLI at that same file, so a value changed here is the value the provider uses."""
from plugins.memory.config_schema import (
    KIND_BOOL,
    KIND_TEXT,
    STORAGE_FLAT_JSON,
    ProviderConfigSchema,
    ProviderField,
)

CONFIG_SCHEMA = ProviderConfigSchema(
    name="agent-si",
    label="agent-si brain (brill-brain)",
    storage=STORAGE_FLAT_JSON,
    docs_url="https://github.com/joelbrilliant/hermes-agent-si#config",
    fields=(
        ProviderField(
            key="principal",
            label="Your name",
            kind=KIND_TEXT,
            placeholder="Alex Example",
            description="The brain's owner. The evidence gate refuses facts that put words or decisions in this "
                        "person's mouth without a quote from something they wrote.",
            inline=True,
        ),
        ProviderField(
            key="brain_dir",
            label="Brain folder",
            kind=KIND_TEXT,
            placeholder="(default: agent-si/brain inside this Hermes home)",
            description="An existing brill-brain vault to share across harnesses instead of creating a separate "
                        "vault inside this Hermes home.",
        ),
        ProviderField(
            key="index_sessions",
            label="Record past agent sessions",
            kind=KIND_BOOL,
            default="true",
            description="Keep what was said in your past Hermes, Claude Code, Codex, Grok and Antigravity sessions "
                        "on this machine beside the brain, to search. Messages that look like secrets are never recorded.",
            inline=True,
        ),
    ),
)
