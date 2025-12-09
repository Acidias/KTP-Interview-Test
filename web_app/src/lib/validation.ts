/**
 * Input validation schemas using Zod
 */

import { z } from 'zod';

// Model configuration schema
export const ModelConfigSchema = z.object({
  model: z.enum([
    'tiny_base',
    'tiny_se',
    'minimal_base',
    'minimal_residual',
    'minimal_se',
    'advanced_base',
    'advanced_residual',
    'advanced_se',
  ]),
  frames: z.union([z.literal(32), z.literal(64)]),
  normalize: z.boolean(),
});

export type ModelConfig = z.infer<typeof ModelConfigSchema>;

// Prediction request schema
export const PredictRequestSchema = z.object({
  filename: z.string()
    .min(1, 'Filename is required')
    .max(255, 'Filename too long')
    .regex(/^[a-zA-Z0-9_\-\.]+$/, 'Invalid filename characters'),
});

export type PredictRequest = z.infer<typeof PredictRequestSchema>;

// File upload validation
export const ALLOWED_VIDEO_TYPES = [
  'video/mp4',
  'video/avi',
  'video/quicktime',
  'video/x-msvideo',
  'video/x-matroska',
  'video/webm',
] as const;

export const ALLOWED_EXTENSIONS = ['mp4', 'avi', 'mov', 'mkv', 'webm'] as const;

export const MAX_FILE_SIZE = 100 * 1024 * 1024; // 100MB

export function validateVideoFile(file: {
  name: string;
  type: string;
  size: number
}): { valid: boolean; error?: string } {
  // Check file size
  if (file.size > MAX_FILE_SIZE) {
    return {
      valid: false,
      error: `File too large. Maximum size is ${MAX_FILE_SIZE / 1024 / 1024}MB`
    };
  }

  // Check file extension
  const ext = file.name.split('.').pop()?.toLowerCase();
  if (!ext || !ALLOWED_EXTENSIONS.includes(ext as typeof ALLOWED_EXTENSIONS[number])) {
    return {
      valid: false,
      error: `Invalid file type. Allowed: ${ALLOWED_EXTENSIONS.join(', ')}`
    };
  }

  // Check MIME type (if available)
  if (file.type && !ALLOWED_VIDEO_TYPES.includes(file.type as typeof ALLOWED_VIDEO_TYPES[number])) {
    return {
      valid: false,
      error: `Invalid MIME type: ${file.type}`
    };
  }

  // Check for suspicious patterns in filename
  if (file.name.includes('..') || file.name.includes('/') || file.name.includes('\\')) {
    return {
      valid: false,
      error: 'Invalid filename: contains path traversal characters'
    };
  }

  return { valid: true };
}

// Sanitize filename for storage
export function sanitizeFilename(filename: string): string {
  // Remove path components
  const baseName = filename.split(/[/\\]/).pop() || filename;

  // Remove special characters except alphanumeric, dash, underscore, dot
  const sanitized = baseName
    .replace(/[^a-zA-Z0-9_\-\.]/g, '_')
    .replace(/\.{2,}/g, '.')
    .replace(/^\.+/, '')
    .substring(0, 200);

  // Ensure it has an extension
  if (!sanitized.includes('.')) {
    return sanitized + '.mp4';
  }

  return sanitized;
}

// Validate and parse JSON body
export async function parseAndValidate<T>(
  request: Request,
  schema: z.ZodSchema<T>
): Promise<{ success: true; data: T } | { success: false; error: string }> {
  try {
    const body = await request.json();
    const result = schema.safeParse(body);

    if (!result.success) {
      const errors = result.error.errors.map(e => `${e.path.join('.')}: ${e.message}`);
      return { success: false, error: errors.join(', ') };
    }

    return { success: true, data: result.data };
  } catch {
    return { success: false, error: 'Invalid JSON body' };
  }
}
