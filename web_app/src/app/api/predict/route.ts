/**
 * Prediction endpoint
 * POST /api/predict
 */

import { NextRequest, NextResponse } from 'next/server';
import path from 'path';
import { existsSync } from 'fs';
import { inferenceClient } from '@/lib/inference-client';
import { checkCombinedRateLimit, rateLimitResponse, getClientIP } from '@/lib/rate-limiter';
import { PredictRequestSchema, parseAndValidate } from '@/lib/validation';
import { logger, createRequestTimer } from '@/lib/logger';

export const dynamic = 'force-dynamic';

const UPLOAD_DIR = path.join(process.cwd(), 'public', 'uploads');

export async function POST(request: NextRequest) {
  const timer = createRequestTimer();
  const ip = getClientIP(request.headers);

  // Rate limiting for predictions
  const rateLimit = checkCombinedRateLimit(request.headers, 'predict');
  const rateLimitError = rateLimitResponse(rateLimit);
  if (rateLimitError) {
    logger.security('Rate limit exceeded on predict', {
      ip,
      fingerprint: rateLimit.fingerprint.fingerprint,
    });
    return rateLimitError;
  }

  // Validate request
  const validation = await parseAndValidate(request, PredictRequestSchema);
  if (!validation.success) {
    logger.warn('Invalid prediction request', { ip, error: validation.error });
    return NextResponse.json(
      { error: 'Invalid request', details: validation.error },
      { status: 400 }
    );
  }

  const { filename } = validation.data;
  const filepath = path.join(UPLOAD_DIR, filename);

  // Check file exists
  if (!existsSync(filepath)) {
    logger.warn('Prediction for non-existent file', { ip, filename });
    return NextResponse.json(
      { error: 'Video file not found' },
      { status: 404 }
    );
  }

  try {
    // Call inference service
    const result = await inferenceClient.predict(filepath);

    logger.request('POST', '/api/predict', {
      ip,
      statusCode: 200,
      duration: timer(),
      context: {
        filename,
        predicted: result.predicted_class,
        confidence: result.predicted_probability,
      },
    });

    return NextResponse.json(result, {
      headers: {
        'X-RateLimit-Remaining': String(rateLimit.remaining),
      },
    });
  } catch (error) {
    logger.error('Prediction failed', {
      error: error instanceof Error ? error.message : 'Unknown error',
      ip,
      filename,
    });

    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Prediction failed' },
      { status: 500 }
    );
  }
}
