# VeritasRAG Frontend

React and TypeScript interface for the VeritasRAG
evidence-grounded document intelligence platform.

## Features

- User registration and authentication
- Protected dashboard
- PDF upload and paginated document library
- Document-specific and multi-document question answering
- Extractive and generative answer modes
- Neural claim verification results
- Source citations and evidence inspection
- Conflict and uncertainty indicators
- Pipeline performance statistics

## Technology Stack

- React
- TypeScript
- Vite
- Tailwind CSS
- React Router
- Lucide icons

## Local Development

Start the FastAPI backend on port 8000.

From the frontend directory:

```bash
npm ci
npm run dev
```

Open:

http://127.0.0.1:5173

The Vite development proxy forwards API requests to the
FastAPI backend.

## Validation

```bash
npm run build
npm run lint
```

## Authentication

JWT access tokens are currently maintained in React memory.
Browser refresh requires re-authentication.

Document ownership and access control are enforced by
the backend.

## Current Limitations

- External LLM response reliability is under development.
- Persistent conversation history is not implemented.
- User feedback collection is planned.
- Production deployment is pending.

See the root README for system architecture, research
experiments, benchmark results and backend configuration.
