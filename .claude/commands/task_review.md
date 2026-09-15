# Task Review Checklist (rag-saas Template)

> **Note:** This checklist is tailored for the **rag-saas** template, which uses a **monorepo structure**. All frontend code lives in `apps/web/`, and the Python RAG processor backend lives in `apps/rag-processor/`. Path references throughout this document reflect this structure.

Use this checklist to verify implementation quality before marking a task complete. Run through each section systematically.

---

## 1. Type Safety (TypeScript)

### 1.1 No `any` Types
```bash
# Search for any types in changed files
grep -r "any" --include="*.ts" --include="*.tsx" <changed-files>
```

**Check for:**
- [ ] No explicit `any` type annotations
- [ ] No implicit `any` from missing types
- [ ] Proper generics used where needed

### 1.2 Explicit Return Types
```typescript
// ❌ Bad
async function getUser(id: string) {
  return await db.query.users.findFirst({ where: eq(users.id, id) });
}

// ✅ Good
async function getUser(id: string): Promise<User | undefined> {
  return await db.query.users.findFirst({ where: eq(users.id, id) });
}
```

**Check for:**
- [ ] All functions have explicit return types
- [ ] Async functions return `Promise<T>`
- [ ] Void functions explicitly return `void` or `Promise<void>`

### 1.3 No Type Assertions Without Justification
```typescript
// ❌ Bad - hiding potential issues
const user = data as User;

// ✅ Good - validate first
if (isUser(data)) {
  const user = data;
}
```

---

## 2. Type Safety (Python - apps/rag-processor/)

> **RAG-specific:** The Python backend handles embeddings generation, vector search, and document processing. Type safety is critical here.

### 2.1 No `Any` Type
```python
# ❌ Bad - avoid Any
from typing import Any
def process_document(data: Any) -> Any:
    pass

# ✅ Good - use specific types
def process_document(data: DocumentPayload) -> ProcessingResult:
    pass
```

**Check for:**
- [ ] No `Any` type imports or usage
- [ ] Use specific types, unions, or TypedDict for complex structures
- [ ] Generic types use proper bounds when needed

### 2.2 Explicit Return Type Annotations
```python
# ❌ Bad - missing return type
def generate_embeddings(text: str):
    return model.encode(text)

# ✅ Good - explicit return type
def generate_embeddings(text: str) -> list[float]:
    return model.encode(text)

# ✅ Good - include None for void functions
def log_processing_stats(stats: ProcessingStats) -> None:
    logger.info(f"Processed {stats.count} documents")
```

**Check for:**
- [ ] All functions have explicit return type annotations
- [ ] Functions that return nothing use `-> None`
- [ ] Async functions use proper async return types

### 2.3 Modern Python Syntax (3.10+)
```python
# ❌ Bad - old style
from typing import Dict, List, Optional, Union

def search(query: str) -> Optional[List[Dict[str, str]]]:
    pass

def process(value: Union[str, int]) -> None:
    pass

# ✅ Good - modern syntax
def search(query: str) -> list[dict[str, str]] | None:
    pass

def process(value: str | int) -> None:
    pass
```

**Check for:**
- [ ] Use `dict[K, V]` not `Dict[K, V]`
- [ ] Use `list[T]` not `List[T]`
- [ ] Use `str | None` not `Optional[str]`
- [ ] Use `X | Y` not `Union[X, Y]`
- [ ] Use `tuple[T, ...]` not `Tuple[T, ...]`

---

## 3. Drizzle ORM

### 3.1 Type-Safe Operators (No Raw SQL)
```typescript
// ❌ Bad - SQL injection risk
sql`${column} = ANY(${array})`;
where: sql`user_id = ${userId}`;

// ✅ Good - Type-safe operators
import { eq, inArray, and, or, isNull, like, between } from 'drizzle-orm';
where: eq(users.id, userId);
where: inArray(posts.status, ['draft', 'published']);
```

**Available operators:** `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `inArray`, `notInArray`, `and`, `or`, `isNull`, `isNotNull`, `like`, `ilike`, `between`

### 3.2 Proper Transaction Usage
```typescript
// ✅ Good - atomic operations
await db.transaction(async (tx) => {
  await tx.insert(orders).values(orderData);
  await tx.update(inventory).set({ quantity: sql`quantity - 1` });
});
```

### 3.3 Select Only Needed Columns
```typescript
// ❌ Bad - fetching everything
const users = await db.select().from(usersTable);

// ✅ Good - specific columns
const users = await db.select({
  id: usersTable.id,
  email: usersTable.email,
}).from(usersTable);
```

---

## 4. Next.js 15 Patterns

### 4.1 Async Params/SearchParams
```typescript
// ✅ Server Components - await the promises
interface PageProps {
  params: Promise<{ id: string }>;
  searchParams: Promise<{ query?: string }>;
}

export default async function Page({ params, searchParams }: PageProps) {
  const { id } = await params;
  const { query } = await searchParams;
}

// ✅ Client Components - use React's use() hook
'use client';
import { use } from 'react';

export default function ClientPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
}
```

### 4.2 revalidatePath with Dynamic Routes
```typescript
// ❌ Bad - missing type parameter for dynamic routes
revalidatePath('/documents/[documentId]');

// ✅ Good - include type parameter for dynamic routes
revalidatePath('/documents/[documentId]', 'page');
revalidatePath('/api/documents', 'layout');

// ✅ OK - static paths don't need the type parameter
revalidatePath('/documents');
revalidatePath('/settings');
```

> **Note:** The second parameter (`'page'` or `'layout'`) is only required for dynamic routes with brackets like `[id]` or `[...slug]`. Static paths work without it.

### 4.3 No Async Client Components
```typescript
// ❌ Bad - async client component
'use client';
export default async function Component() { // ERROR
  const data = await fetchData();
}

// ✅ Good - use hooks for data fetching
'use client';
import { useEffect, useState } from 'react';

export default function Component() {
  const [data, setData] = useState(null);
  useEffect(() => {
    fetchData().then(setData);
  }, []);
}
```

---

## 5. Server/Client Separation

### 5.1 File Naming Convention
```
apps/web/lib/
├── storage-client.ts    # Client-safe: constants, types, pure functions
├── storage.ts           # Server-only: DB access, can re-export from -client
├── auth-client.ts       # Client-safe auth utilities
└── auth.ts              # Server-only auth (createClient, etc.)
```

### 5.2 No Mixed Imports
```typescript
// ❌ Bad - mixed concerns in one file
// apps/web/lib/utils.ts
import { createClient } from '@/lib/supabase/server';  // Server-only
export const MAX_SIZE = 10 * 1024 * 1024;              // Client-safe

// ✅ Good - separate files
// apps/web/lib/utils-client.ts
export const MAX_SIZE = 10 * 1024 * 1024;

// apps/web/lib/utils.ts
import { createClient } from '@/lib/supabase/server';
export { MAX_SIZE } from './utils-client';
```

### 5.3 Server-Only Imports Check
```typescript
// These imports are SERVER-ONLY - never import in 'use client' files:
import { createClient } from '@/lib/supabase/server';
import { db } from '@/lib/drizzle';
import { headers, cookies } from 'next/headers';
```

---

## 6. Security

### 6.1 Authentication on Protected Routes
```typescript
// ✅ Every protected API route must check auth
export async function POST(request: Request): Promise<Response> {
  const supabase = await createClient();
  const { data: { user }, error } = await supabase.auth.getUser();

  if (error || !user) {
    return Response.json({ error: 'Unauthorized' }, { status: 401 });
  }

  // ... rest of handler
}
```

### 6.2 Public Routes Configuration
Public routes are configured in `apps/web/lib/supabase/middleware.ts`:

```typescript
// apps/web/lib/supabase/middleware.ts
const publicRoutes = ["/", "/cookies", "/privacy", "/terms"];
const publicPatterns = ["/auth"];

const isPublicRoute =
  publicRoutes.includes(request.nextUrl.pathname) ||
  publicPatterns.some((pattern) =>
    request.nextUrl.pathname.startsWith(pattern)
  );
```

**When adding new public routes:**
- [ ] Add exact paths to `publicRoutes` array
- [ ] Add prefix patterns to `publicPatterns` array
- [ ] Webhooks are auto-skipped: `/api/webhooks/*`

### 6.3 Input Validation
```typescript
// ✅ Validate all user input
import { z } from 'zod';

const CreatePostSchema = z.object({
  title: z.string().min(1).max(200),
  content: z.string().min(1),
  published: z.boolean().default(false),
});

export async function POST(request: Request): Promise<Response> {
  const body = await request.json();
  const result = CreatePostSchema.safeParse(body);

  if (!result.success) {
    return Response.json({ error: result.error.issues }, { status: 400 });
  }

  // Use result.data - it's typed!
}
```

### 6.4 No Secrets in Client Code
```typescript
// ❌ Bad - exposing secrets
const apiKey = process.env.STRIPE_SECRET_KEY; // In client component

// ✅ Good - only NEXT_PUBLIC_ vars in client
const publishableKey = process.env.NEXT_PUBLIC_STRIPE_PUBLISHABLE_KEY;
```

---

## 7. Error Handling

### 7.1 Consistent Error Responses
```typescript
// ✅ Standard error response format
return Response.json(
  { error: 'Resource not found' },
  { status: 404 }
);

// ✅ With details for validation errors
return Response.json(
  { error: 'Validation failed', details: result.error.issues },
  { status: 400 }
);
```

### 7.2 Try-Catch for External Calls
```typescript
// ✅ Wrap external API calls
try {
  const response = await stripe.customers.create({ email });
  return Response.json({ customerId: response.id });
} catch (error) {
  console.error('Stripe error:', error);
  return Response.json(
    { error: 'Payment service unavailable' },
    { status: 503 }
  );
}
```

### 7.3 Database Error Handling
```typescript
// ✅ Handle database errors gracefully
try {
  await db.insert(users).values(userData);
} catch (error) {
  if (error.code === '23505') { // Unique violation
    return Response.json({ error: 'Email already exists' }, { status: 409 });
  }
  console.error('Database error:', error);
  return Response.json({ error: 'Database error' }, { status: 500 });
}
```

---

## 8. Server Actions

### 8.1 Proper Server Action Structure
```typescript
// ✅ Server action with auth check
'use server';

import { createClient } from '@/lib/supabase/server';
import { revalidatePath } from 'next/cache';

export async function updateProfile(formData: FormData): Promise<{ error?: string }> {
  const supabase = await createClient();
  const { data: { user }, error: authError } = await supabase.auth.getUser();

  if (authError || !user) {
    return { error: 'Unauthorized' };
  }

  const name = formData.get('name') as string;

  // Validate input
  if (!name || name.length < 2) {
    return { error: 'Name must be at least 2 characters' };
  }

  // Perform action
  await db.update(profiles)
    .set({ name, updatedAt: new Date() })
    .where(eq(profiles.userId, user.id));

  revalidatePath('/profile');
  return {};
}
```

### 8.2 Return Types for Actions
```typescript
// ✅ Define clear return types
type ActionResult<T = void> =
  | { success: true; data: T }
  | { success: false; error: string };

export async function createPost(data: CreatePostInput): Promise<ActionResult<{ id: string }>> {
  // ...
  return { success: true, data: { id: post.id } };
}
```

---

## 9. RAG-Specific Patterns

> **Note:** Core RAG functionality (embeddings, vector search, document chunking) is implemented in the Python backend at `apps/rag-processor/`.

### 9.1 Python Backend Responsibilities
The `apps/rag-processor/` handles:
- Document parsing and chunking
- Embedding generation (OpenAI, local models)
- Vector similarity search via pgvector
- Document processing pipelines

### 9.2 Frontend/Backend Communication
```typescript
// apps/web/app/api/documents/process/route.ts
// ✅ API routes communicate with Python backend
export async function POST(request: Request): Promise<Response> {
  // Auth check first
  const supabase = await createClient();
  const { data: { user }, error } = await supabase.auth.getUser();

  if (error || !user) {
    return Response.json({ error: 'Unauthorized' }, { status: 401 });
  }

  // Call Python backend for processing
  const response = await fetch(`${process.env.RAG_PROCESSOR_URL}/process`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ documentId, userId: user.id }),
  });

  // Handle response...
}
```

### 9.3 Vector Search Types
```typescript
// ✅ Properly typed search results
interface SearchResult {
  documentId: string;
  chunkId: string;
  content: string;
  similarity: number;
  metadata: Record<string, string>;
}

async function searchDocuments(
  query: string,
  userId: string,
  limit: number = 10
): Promise<SearchResult[]> {
  // Implementation...
}
```

---

## 10. Code Quality

### 10.1 No TODO/FIXME in Production Code
```bash
# Check for leftover TODOs
grep -r "TODO\|FIXME\|XXX\|HACK" --include="*.ts" --include="*.tsx" --include="*.py" <changed-files>
```

### 10.2 No Console Statements (Except Error Logging)
```typescript
// ❌ Bad - debug logging
console.log('user:', user);

// ✅ OK - error logging
console.error('Failed to process payment:', error);
```

### 10.3 No Commented-Out Code
```typescript
// ❌ Bad - dead code
// const oldImplementation = () => { ... };

// ✅ Good - remove it entirely, git has history
```

### 10.4 Consistent Naming
- **Files:** kebab-case (`user-profile.tsx`)
- **Components:** PascalCase (`UserProfile`)
- **Functions:** camelCase (`getUserProfile`)
- **Constants:** SCREAMING_SNAKE_CASE (`MAX_FILE_SIZE`)
- **Types/Interfaces:** PascalCase (`UserProfile`, `CreateUserInput`)
- **Python:** snake_case for functions/variables (`process_document`), PascalCase for classes (`DocumentProcessor`)

---

## 11. Testing Checklist

### 11.1 Manual Testing
- [ ] Happy path works as expected
- [ ] Error states handled gracefully
- [ ] Loading states display correctly
- [ ] Auth redirects work properly

### 11.2 Edge Cases
- [ ] Empty states handled
- [ ] Invalid input rejected
- [ ] Unauthorized access blocked
- [ ] Network errors handled

### 11.3 Type Checking
```bash
# Run TypeScript compiler (from apps/web/)
npm run typecheck
# or
npx tsc --noEmit

# Run Python type checker (from apps/rag-processor/)
uv run mypy .
# or
uv run pyright
```

---

## 12. Final Verification

Before marking complete, verify:

**TypeScript (apps/web/):**
- [ ] `npm run typecheck` passes (or `npx tsc --noEmit`)
- [ ] `npm run lint` passes
- [ ] No `any` types introduced
- [ ] All functions have explicit return types
- [ ] Server/client separation maintained
- [ ] Auth checks on all protected routes
- [ ] Input validation on all user input
- [ ] Error handling is consistent
- [ ] No debug console.logs left behind
- [ ] revalidatePath includes type parameter for dynamic routes

**Python (apps/rag-processor/):**
- [ ] Type checker passes (mypy/pyright)
- [ ] No `Any` types introduced
- [ ] All functions have explicit return type annotations
- [ ] Modern Python syntax used (`dict`, `list`, `|` union)
- [ ] Error handling is consistent

---

## Quick Reference: Common Mistakes

| Mistake | Fix |
|---------|-----|
| `any` type (TS) | Use specific type or generic |
| `Any` type (Python) | Use specific type or TypedDict |
| Missing return type | Add explicit `: ReturnType` or `-> Type` |
| Raw SQL in Drizzle | Use `eq`, `inArray`, etc. |
| Async client component | Use `useEffect` + `useState` |
| Missing auth check | Add `getUser()` check first |
| `revalidatePath('/path/[id]')` | `revalidatePath('/path/[id]', 'page')` |
| Server import in client | Create `-client.ts` file |
| `console.log` debugging | Remove or change to `console.error` |
| `Dict[str, str]` (Python) | Use `dict[str, str]` |
| `Optional[str]` (Python) | Use `str \| None` |
| Wrong path reference | Remember: frontend is in `apps/web/` |
