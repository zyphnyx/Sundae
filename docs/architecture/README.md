# Architecture Diagrams

Editable sources + rendered exports for the SUNDAE system architecture.

| Diagram | Source | Exports |
|---|---|---|
| System context (containers & external services) | `system-context.mmd` | `.svg` (editable vector) · `.png` (2x) |
| Deployment topology (docker compose) | `deployment-topology.mmd` | `.svg` · `.png` |
| Document ingestion pipeline (write path) | `ingestion-pipeline.mmd` | `.svg` · `.png` |
| RAG query pipeline (read path) | `rag-query-pipeline.mmd` | `.svg` · `.png` |

## Editing

- **Text-level edit (recommended):** edit the `.mmd` file, then re-render:
  `python render_diagrams.py` (requires `npm i -g @mermaid-js/mermaid-cli`).
  You can also paste any `.mmd` into <https://mermaid.live> or draw.io
  (Arrange → Insert → Advanced → Mermaid) to edit visually.
- **Vector edit:** the `.svg` files use native `<text>` elements (no HTML
  `foreignObject`), so Inkscape, Figma, Illustrator, and draw.io can edit
  them directly.
- The script also post-processes SVGs (mermaid v11 emits HTML labels by
  default) and disables `useMaxWidth` so exports render at natural size.

Rendered: 2026-08-22.
