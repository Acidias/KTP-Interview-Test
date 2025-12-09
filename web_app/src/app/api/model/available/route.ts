/**
 * Get available models endpoint
 * GET /api/model/available
 */

import { NextRequest, NextResponse } from 'next/server';
import { inferenceClient } from '@/lib/inference-client';
import { checkCombinedRateLimit, rateLimitResponse, getClientIP } from '@/lib/rate-limiter';
import { logger, createRequestTimer } from '@/lib/logger';

export const dynamic = 'force-dynamic';

export async function GET(request: NextRequest) {
  const timer = createRequestTimer();
  const ip = getClientIP(request.headers);

  // Rate limiting
  const rateLimit = checkCombinedRateLimit(request.headers, 'default');
  const rateLimitError = rateLimitResponse(rateLimit);
  if (rateLimitError) {
    logger.security('Rate limit exceeded on available models', { ip });
    return rateLimitError;
  }

  try {
    const models = await inferenceClient.getAvailableModels();

    logger.request('GET', '/api/model/available', {
      ip,
      statusCode: 200,
      duration: timer(),
    });

    return NextResponse.json(models, {
      headers: {
        'X-RateLimit-Remaining': String(rateLimit.remaining),
        'Cache-Control': 'public, max-age=60', // Cache for 1 minute
      },
    });
  } catch (error) {
    logger.error('Failed to get available models', {
      error: error instanceof Error ? error.message : 'Unknown error',
      ip,
    });

    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Failed to get available models' },
      { status: 500 }
    );
  }
}
