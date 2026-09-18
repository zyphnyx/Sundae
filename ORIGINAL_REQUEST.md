# Original User Request

## Initial Request — 2026-06-08T11:46:55Z

Improve the Sundae RAG chatbot platform by coordinating three specialized roles (Consultant/Planner, Coder, and Auditor). The primary focus is to deliver an outstanding User Experience (UX) and complete the OCR system integration.

Working directory: C:\Users\zypny\Desktop\Sundae
Integrity mode: demo

## Requirements

### R1. Collaboration & Approval Guardrail
- The Consultant agent must write all proposed plans, architectures, and tasks to `proposed_plan.md` in the project directory.
- The agent team must stop and wait for the user's explicit approval in the chat before executing any task or modifying code.

### R2. OCR Integration Complete (Frontend & Ingestion)
- Modify the frontend to support scanned PDFs and image file uploads (PNG, JPG, etc.), including updating drag-and-drop zones, icons, and error message translations (i18n).
- Update the backend's `upload_document` endpoint to accept image file types and run them through the local OCR service, following the design in `Implement_plan_OCR.md`.

### R3. UX Auditing & Optimization
- Review and audit the frontend for UI/UX flaws (e.g., missing loading states, layout misalignments, unhandled error states, and responsive design issues).
- Propose specific, high-impact UX improvements in `proposed_plan.md` and implement them upon user approval.

### R4. Integrity Constraints
- Do not import or install new libraries or frameworks for core functionality without prior approval in `proposed_plan.md`.
- Under no circumstances should the team read or inspect test source files (e.g., pytest files) to hardcode test expectations. Implement actual logic.

## Acceptance Criteria

### Technical Correctness
- [ ] Backend runs successfully and accepts image uploads with text successfully extracted via OCR.
- [ ] Frontend builds cleanly with zero TypeScript compiler errors (`tsc --noEmit`).
- [ ] Existing tests run and pass without regressions.

### Collaboration & UX Quality
- [ ] Every major code change is preceded by a documented proposal in `proposed_plan.md` and user approval.
- [ ] Frontend UI conforms to the existing design system (sleek dark mode elements, smooth transitions, clear loading states).
- [ ] No unapproved libraries are added to `requirements.txt` or `package.json`.
