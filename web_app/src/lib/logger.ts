/**
 * Production-grade Logger with structured logging
 */

type LogLevel = 'debug' | 'info' | 'warn' | 'error';

interface LogEntry {
  timestamp: string;
  level: LogLevel;
  message: string;
  context?: Record<string, unknown>;
  requestId?: string;
  ip?: string;
  userAgent?: string;
  endpoint?: string;
  duration?: number;
  statusCode?: number;
}

const LOG_LEVELS: Record<LogLevel, number> = {
  debug: 0,
  info: 1,
  warn: 2,
  error: 3,
};

const CURRENT_LOG_LEVEL: LogLevel =
  (process.env.LOG_LEVEL as LogLevel) ||
  (process.env.NODE_ENV === 'production' ? 'info' : 'debug');

function shouldLog(level: LogLevel): boolean {
  return LOG_LEVELS[level] >= LOG_LEVELS[CURRENT_LOG_LEVEL];
}

function formatLog(entry: LogEntry): string {
  if (process.env.NODE_ENV === 'production') {
    // JSON format for production (easier to parse in log aggregators)
    return JSON.stringify(entry);
  }

  // Pretty format for development
  const { timestamp, level, message, context, ...rest } = entry;
  const contextStr = context ? ` ${JSON.stringify(context)}` : '';
  const restStr = Object.keys(rest).length > 0 ? ` ${JSON.stringify(rest)}` : '';
  return `[${timestamp}] ${level.toUpperCase()}: ${message}${contextStr}${restStr}`;
}

function log(level: LogLevel, message: string, context?: Record<string, unknown>) {
  if (!shouldLog(level)) return;

  const entry: LogEntry = {
    timestamp: new Date().toISOString(),
    level,
    message,
    context,
  };

  const formatted = formatLog(entry);

  switch (level) {
    case 'error':
      console.error(formatted);
      break;
    case 'warn':
      console.warn(formatted);
      break;
    default:
      console.log(formatted);
  }
}

export const logger = {
  debug: (message: string, context?: Record<string, unknown>) => log('debug', message, context),
  info: (message: string, context?: Record<string, unknown>) => log('info', message, context),
  warn: (message: string, context?: Record<string, unknown>) => log('warn', message, context),
  error: (message: string, context?: Record<string, unknown>) => log('error', message, context),

  // Request logging helper
  request: (
    method: string,
    endpoint: string,
    options: {
      ip?: string;
      userAgent?: string;
      requestId?: string;
      statusCode?: number;
      duration?: number;
      context?: Record<string, unknown>;
    } = {}
  ) => {
    const entry: LogEntry = {
      timestamp: new Date().toISOString(),
      level: options.statusCode && options.statusCode >= 400 ? 'warn' : 'info',
      message: `${method} ${endpoint}`,
      ...options,
    };

    const formatted = formatLog(entry);

    if (entry.level === 'warn') {
      console.warn(formatted);
    } else {
      console.log(formatted);
    }
  },

  // Security event logging
  security: (event: string, context: Record<string, unknown>) => {
    log('warn', `SECURITY: ${event}`, context);
  },
};

/**
 * Request timing middleware helper
 */
export function createRequestTimer() {
  const start = Date.now();
  return () => Date.now() - start;
}
