/**
 * Model management endpoints
 * GET /api/model - Get current model info
 * POST /api/model - Switch model
 */

import { NextRequest, NextResponse } from 'next/server';
import { inferenceClient } from '@/lib/inference-client';
import { checkCombinedRateLimit, rateLimitResponse } from '@/lib/rate-limiter';
import { ModelConfigSchema, parseAndValidate } from '@/lib/validation';
import { logger, createRequestTimer } from '@/lib/logger';
import { getClientIP } from '@/lib/rate-limiter';

export const dynamic = 'force-dynamic';

// GET /api/model - Get current model info
export async function GET(request: NextRequest) {
  const timer = createRequestTimer();
  const ip = getClientIP(request.headers);

  // Rate limiting
  const rateLimit = checkCombinedRateLimit(request.headers, 'default');
  const rateLimitError = rateLimitResponse(rateLimit);
  if (rateLimitError) {
    logger.security('Rate limit exceeded on model info', { ip, fingerprint: rateLimit.fingerprint.fingerprint });
    return rateLimitError;
  }

  try {
    const modelInfo = await inferenceClient.getModelInfo();

    logger.request('GET', '/api/model', {
      ip,
      statusCode: 200,
      duration: timer(),
    });

    return NextResponse.json(modelInfo, {
      headers: {
        'X-RateLimit-Remaining': String(rateLimit.remaining),
        'Cache-Control': 'private, max-age=5',
      },
    });
  } catch (error) {
    logger.error('Failed to get model info', {
      error: error instanceof Error ? error.message : 'Unknown error',
      ip,
    });

    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Failed to get model info' },
      { status: 500 }
    );
  }
}

// POST /api/model - Switch model
export async function POST(request: NextRequest) {
  const timer = createRequestTimer();
  const ip = getClientIP(request.headers);

  // Rate limiting (stricter for model switching)
  const rateLimit = checkCombinedRateLimit(request.headers, 'modelSwitch');
  const rateLimitError = rateLimitResponse(rateLimit);
  if (rateLimitError) {
    logger.security('Rate limit exceeded on model switch', { ip, fingerprint: rateLimit.fingerprint.fingerprint });
    return rateLimitError;
  }

  // Validate request body
  const validation = await parseAndValidate(request, ModelConfigSchema);
  if (!validation.success) {
    logger.warn('Invalid model switch request', { ip, error: validation.error });
    return NextResponse.json(
      { error: 'Invalid request', details: validation.error },
      { status: 400 }
    );
  }

  const { model, frames, normalize } = validation.data;

  try {
    const result = await inferenceClient.switchModel({ model, frames, normalize });

    logger.request('POST', '/api/model', {
      ip,
      statusCode: 200,
      duration: timer(),
      context: { model, frames, normalize },
    });

    return NextResponse.json(result, {
      headers: {
        'X-RateLimit-Remaining': String(rateLimit.remaining),
      },
    });
  } catch (error) {
    logger.error('Failed to switch model', {
      error: error instanceof Error ? error.message : 'Unknown error',
      ip,
      context: { model, frames, normalize },
    });

    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Failed to switch model' },
      { status: 500 }
    );
  }
}
