# Human Action Recognition Application

## Overview

This is a Human Action Recognition web application that allows users to upload images or videos to detect and classify human actions using AI/ML technology. The application features a single-page interface with drag-and-drop file upload capabilities, real-time processing feedback, and detailed prediction results.

The project is built as a full-stack TypeScript application with a React frontend and Express backend, following Material Design principles for a utility-focused, clarity-driven user experience.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture

**Framework & Build System:**
- React 18+ with TypeScript for type-safe component development
- Vite as the build tool and development server for fast HMM and optimized production builds
- Wouter for lightweight client-side routing

**UI Component System:**
- shadcn/ui component library with Radix UI primitives for accessible, composable components
- Tailwind CSS for utility-first styling with custom design tokens
- Material Design principles with custom spacing, typography, and color systems defined in `design_guidelines.md`

**State Management:**
- TanStack React Query (v5) for server state management, caching, and API request handling
- Local component state using React hooks for UI interactions
- Custom hooks for reusable logic (e.g., `use-mobile`, `use-toast`)

**File Upload System:**
- Drag-and-drop interface with visual feedback states (default, hover, drag-over, disabled)
- File validation: JPG, PNG, MP4 formats with 100MB size limit
- Preview generation for uploaded files before processing

### Backend Architecture

**Server Framework:**
- Express.js as the HTTP server framework
- TypeScript for type safety across the entire backend
- Custom middleware for request logging and JSON parsing

**Data Storage:**
- In-memory storage implementation (`MemStorage`) for development
- Drizzle ORM configured for PostgreSQL with migration support
- Neon serverless PostgreSQL driver for production database connectivity
- Schema defined in `shared/schema.ts` for type-safe database operations

**API Design:**
- RESTful API structure with `/api` prefix for all application routes
- Shared TypeScript types between frontend and backend via `shared/schema.ts`
- Centralized error handling and response formatting

### External Dependencies

**Third-Party Services:**
- External ML/AI API endpoint at `http://localhost:8000` for human action prediction
- The `/predict` endpoint accepts multipart form data with file uploads
- 2-minute timeout configured for video processing requests

**Database:**
- PostgreSQL database (production)
- Connection managed via `DATABASE_URL` environment variable
- Drizzle ORM for schema definition and query building
- Migration system configured in `drizzle.config.ts`

**UI Libraries:**
- Radix UI primitives for 20+ accessible component patterns (dialogs, popovers, dropdowns, etc.)
- Lucide React for consistent iconography
- Google Fonts (Inter) for typography
- TailwindCSS for responsive design utilities

**Development Tools:**
- Replit-specific plugins for runtime error overlay and development banner
- TSX for running TypeScript in Node.js
- esbuild for production backend bundling

**API Communication:**
- Axios for HTTP client with timeout and error handling
- FormData API for multipart file uploads
- Custom `ApiService` class wrapping prediction endpoints

**Validation & Forms:**
- Zod for runtime schema validation
- React Hook Form with Hookform Resolvers for form state management
- Drizzle Zod for database schema validation

**Session Management:**
- `connect-pg-simple` for PostgreSQL-backed session storage (configured but not actively used in current implementation)