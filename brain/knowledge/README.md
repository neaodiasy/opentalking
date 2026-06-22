# Knowledge base

Drop your own Markdown documents here. The brain's retrieval layer
(`brain/retrieval.py`) loads every `*.md` file under this directory and uses
them as grounding context for the LLM during conversation.

Default behavior with an empty directory: the assistant answers from the
system prompt alone — useful for a generic chat demo.

To enable RAG-style grounding, add files like:

```
brain/knowledge/
├── company.md       # who you are
├── product.md       # what you sell / build
├── faq.md           # common questions and canonical answers
└── policies.md      # tone, things to avoid, escalation rules
```

Files are reloaded on brain startup. There is no size limit enforced here,
but the brain truncates retrieved chunks to fit the LLM context window.
