/**
 * Health check endpoint
 * GET /api/health
 */

import { NextResponse } from 'next/server';
import { inferenceClient } from '@/lib/inference-client';
import { getRateLimitStats } from '@/lib/rate-limiter';
import { logger } from '@/lib/logger';

export const dynamic = 'force-dynamic';

export async function GET() {
  const startTime = Date.now();

  try {
    // Check inference service
    let inferenceHealth;
    try {
      inferenceHealth = await inferenceClient.health();
    } catch {
      inferenceHealth = { status: 'unavailable', error: 'Cannot reach inference service' };
    }

    const response = {
      status: 'healthy',
      timestamp: new Date().toISOString(),
      uptime: process.uptime(),
      version: process.env.npm_package_version || '1.0.0',
      services: {
        inference: inferenceHealth,
      },
      stats: {
        rateLimit: getRateLimitStats(),
      },
      responseTime: Date.now() - startTime,
    };

    logger.info('Health check', { responseTime: response.responseTime });

    return NextResponse.json(response);
  } catch (error) {
    logger.error('Health check failed', {
      error: error instanceof Error ? error.message : 'Unknown error',
    });

    return NextResponse.json(
      {
        status: 'unhealthy',
        timestamp: new Date().toISOString(),
        error: error instanceof Error ? error.message : 'Unknown error',
      },
      { status: 503 }
    );
  }
}
