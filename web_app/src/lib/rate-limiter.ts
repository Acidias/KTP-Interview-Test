/**
 * Production-grade Rate Limiter with multiple strategies:
 * 1. IP-based rate limiting
 * 2. Request fingerprinting (headers + user-agent + etc)
 * 3. Sliding window algorithm
 * 4. Token bucket for burst handling
 */

import { LRUCache } from 'lru-cache';
import crypto from 'crypto';

interface RateLimitConfig {
  windowMs: number;      // Time window in milliseconds
  maxRequests: number;   // Max requests per window
  burstLimit?: number;   // Allow burst up to this limit
  blockDuration?: number; // How long to block after limit exceeded (ms)
}

interface RateLimitEntry {
  count: number;
  windowStart: number;
  tokens: number;
  lastTokenRefill: number;
  blocked: boolean;
  blockedUntil: number;
}

interface RequestFingerprint {
  ip: string;
  userAgent: string;
  acceptLanguage: string;
  acceptEncoding: string;
  connection: string;
  fingerprint: string;
}

// LRU Cache to store rate limit data (auto-cleanup)
const rateLimitCache = new LRUCache<string, RateLimitEntry>({
  max: 10000,
  ttl: 1000 * 60 * 60, // 1 hour TTL
});

// Blocked IPs/fingerprints cache
const blockedCache = new LRUCache<string, number>({
  max: 5000,
  ttl: 1000 * 60 * 60 * 24, // 24 hour TTL for blocks
});

// Default configurations for different endpoints
export const RATE_LIMIT_CONFIGS = {
  default: {
    windowMs: 60 * 1000,     // 1 minute
    maxRequests: 60,         // 60 requests per minute
    burstLimit: 10,          // Allow burst of 10
    blockDuration: 5 * 60 * 1000, // 5 minute block
  },
  upload: {
    windowMs: 60 * 1000,     // 1 minute
    maxRequests: 5,          // 5 uploads per minute
    burstLimit: 2,
    blockDuration: 10 * 60 * 1000, // 10 minute block
  },
  predict: {
    windowMs: 60 * 1000,     // 1 minute
    maxRequests: 20,         // 20 predictions per minute
    burstLimit: 5,
    blockDuration: 5 * 60 * 1000,
  },
  modelSwitch: {
    windowMs: 60 * 1000,
    maxRequests: 30,
    burstLimit: 5,
    blockDuration: 2 * 60 * 1000,
  },
  progress: {
    windowMs: 60 * 1000,     // 1 minute
    maxRequests: 300,        // 300 requests per minute (5/sec for polling)
    burstLimit: 20,
    blockDuration: 1 * 60 * 1000, // 1 minute block (short)
  },
} as const;

/**
 * Generate a unique fingerprint from request headers
 */
export function generateFingerprint(headers: Headers, ip: string): RequestFingerprint {
  const userAgent = headers.get('user-agent') || '';
  const acceptLanguage = headers.get('accept-language') || '';
  const acceptEncoding = headers.get('accept-encoding') || '';
  const connection = headers.get('connection') || '';

  // Additional headers for fingerprinting
  const secChUa = headers.get('sec-ch-ua') || '';
  const secChUaPlatform = headers.get('sec-ch-ua-platform') || '';
  const secChUaMobile = headers.get('sec-ch-ua-mobile') || '';

  // Create a hash from all fingerprint components
  const fingerprintData = [
    ip,
    userAgent,
    acceptLanguage,
    acceptEncoding,
    secChUa,
    secChUaPlatform,
    secChUaMobile,
  ].join('|');

  const fingerprint = crypto
    .createHash('sha256')
    .update(fingerprintData)
    .digest('hex')
    .substring(0, 32);

  return {
    ip,
    userAgent,
    acceptLanguage,
    acceptEncoding,
    connection,
    fingerprint,
  };
}

/**
 * Extract client IP from request headers
 */
export function getClientIP(headers: Headers): string {
  // Check various headers for the real IP (in order of preference)
  const forwardedFor = headers.get('x-forwarded-for');
  if (forwardedFor) {
    // Take the first IP in the chain (client IP)
    return forwardedFor.split(',')[0].trim();
  }

  const realIP = headers.get('x-real-ip');
  if (realIP) return realIP;

  const cfConnectingIP = headers.get('cf-connecting-ip'); // Cloudflare
  if (cfConnectingIP) return cfConnectingIP;

  const trueClientIP = headers.get('true-client-ip'); // Akamai
  if (trueClientIP) return trueClientIP;

  return 'unknown';
}

/**
 * Check if a request should be rate limited
 */
export function checkRateLimit(
  identifier: string,
  config: RateLimitConfig = RATE_LIMIT_CONFIGS.default
): { allowed: boolean; remaining: number; resetIn: number; reason?: string } {
  const now = Date.now();
  const { windowMs, maxRequests, burstLimit = 0, blockDuration = 0 } = config;

  // Check if blocked
  const blockedUntil = blockedCache.get(identifier);
  if (blockedUntil && blockedUntil > now) {
    return {
      allowed: false,
      remaining: 0,
      resetIn: blockedUntil - now,
      reason: 'BLOCKED',
    };
  }

  // Get or create rate limit entry
  let entry = rateLimitCache.get(identifier);

  if (!entry) {
    entry = {
      count: 0,
      windowStart: now,
      tokens: burstLimit,
      lastTokenRefill: now,
      blocked: false,
      blockedUntil: 0,
    };
  }

  // Sliding window: reset if window has passed
  if (now - entry.windowStart > windowMs) {
    entry.count = 0;
    entry.windowStart = now;
  }

  // Token bucket: refill tokens over time
  const timeSinceRefill = now - entry.lastTokenRefill;
  const tokensToAdd = Math.floor(timeSinceRefill / (windowMs / burstLimit));
  if (tokensToAdd > 0) {
    entry.tokens = Math.min(burstLimit, entry.tokens + tokensToAdd);
    entry.lastTokenRefill = now;
  }

  // Check if over limit
  if (entry.count >= maxRequests) {
    // Try to use burst token
    if (entry.tokens > 0) {
      entry.tokens--;
      entry.count++;
      rateLimitCache.set(identifier, entry);

      return {
        allowed: true,
        remaining: Math.max(0, maxRequests - entry.count),
        resetIn: windowMs - (now - entry.windowStart),
        reason: 'BURST',
      };
    }

    // Block the identifier
    if (blockDuration > 0) {
      blockedCache.set(identifier, now + blockDuration);
    }

    return {
      allowed: false,
      remaining: 0,
      resetIn: windowMs - (now - entry.windowStart),
      reason: 'RATE_LIMITED',
    };
  }

  // Allow request
  entry.count++;
  rateLimitCache.set(identifier, entry);

  return {
    allowed: true,
    remaining: Math.max(0, maxRequests - entry.count),
    resetIn: windowMs - (now - entry.windowStart),
  };
}

/**
 * Combined rate limiting using both IP and fingerprint
 */
export function checkCombinedRateLimit(
  headers: Headers,
  endpoint: keyof typeof RATE_LIMIT_CONFIGS = 'default'
): {
  allowed: boolean;
  remaining: number;
  resetIn: number;
  reason?: string;
  fingerprint: RequestFingerprint;
} {
  const ip = getClientIP(headers);
  const fingerprint = generateFingerprint(headers, ip);
  const config = RATE_LIMIT_CONFIGS[endpoint];

  // Check IP-based rate limit
  const ipResult = checkRateLimit(`ip:${endpoint}:${ip}`, config);
  if (!ipResult.allowed) {
    return { ...ipResult, fingerprint };
  }

  // Check fingerprint-based rate limit (stricter)
  const fingerprintConfig = {
    ...config,
    maxRequests: Math.floor(config.maxRequests * 0.8), // 80% of IP limit
  };
  const fpResult = checkRateLimit(`fp:${endpoint}:${fingerprint.fingerprint}`, fingerprintConfig);

  return {
    allowed: fpResult.allowed,
    remaining: Math.min(ipResult.remaining, fpResult.remaining),
    resetIn: Math.max(ipResult.resetIn, fpResult.resetIn),
    reason: fpResult.reason,
    fingerprint,
  };
}

/**
 * Middleware helper for API routes
 */
export function rateLimitResponse(
  result: ReturnType<typeof checkCombinedRateLimit>
): Response | null {
  if (result.allowed) return null;

  return new Response(
    JSON.stringify({
      error: 'Too Many Requests',
      message: result.reason === 'BLOCKED'
        ? 'You have been temporarily blocked due to excessive requests'
        : 'Rate limit exceeded. Please try again later.',
      retryAfter: Math.ceil(result.resetIn / 1000),
    }),
    {
      status: 429,
      headers: {
        'Content-Type': 'application/json',
        'Retry-After': String(Math.ceil(result.resetIn / 1000)),
        'X-RateLimit-Remaining': String(result.remaining),
        'X-RateLimit-Reset': String(Math.ceil(result.resetIn / 1000)),
      },
    }
  );
}

/**
 * Get rate limit stats (for monitoring)
 */
export function getRateLimitStats() {
  return {
    cacheSize: rateLimitCache.size,
    blockedCount: blockedCache.size,
  };
}
