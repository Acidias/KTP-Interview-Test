/**
 * Video upload endpoint
 * POST /api/upload
 */

import { NextRequest, NextResponse } from 'next/server';
import { writeFile, mkdir, unlink } from 'fs/promises';
import { existsSync } from 'fs';
import { exec } from 'child_process';
import { promisify } from 'util';
import path from 'path';
import { v4 as uuidv4 } from 'uuid';
import { checkCombinedRateLimit, rateLimitResponse, getClientIP } from '@/lib/rate-limiter';
import { validateVideoFile, sanitizeFilename, MAX_FILE_SIZE } from '@/lib/validation';
import { logger, createRequestTimer } from '@/lib/logger';

const execAsync = promisify(exec);

export const dynamic = 'force-dynamic';

// Upload directory
const UPLOAD_DIR = path.join(process.cwd(), 'public', 'uploads');

// Ensure upload directory exists
async function ensureUploadDir() {
  if (!existsSync(UPLOAD_DIR)) {
    await mkdir(UPLOAD_DIR, { recursive: true });
  }
}

// Convert AVI to MP4 using ffmpeg
async function convertToMp4(inputPath: string, outputPath: string): Promise<boolean> {
  try {
    await execAsync(`ffmpeg -i "${inputPath}" -c:v libx264 -preset fast -crf 23 -c:a aac -y "${outputPath}"`);
    return true;
  } catch (error) {
    logger.error('FFmpeg conversion failed', { error });
    return false;
  }
}

export async function POST(request: NextRequest) {
  const timer = createRequestTimer();
  const ip = getClientIP(request.headers);

  // Strict rate limiting for uploads
  const rateLimit = checkCombinedRateLimit(request.headers, 'upload');
  const rateLimitError = rateLimitResponse(rateLimit);
  if (rateLimitError) {
    logger.security('Rate limit exceeded on upload', {
      ip,
      fingerprint: rateLimit.fingerprint.fingerprint,
    });
    return rateLimitError;
  }

  try {
    await ensureUploadDir();

    // Parse form data
    const formData = await request.formData();
    const file = formData.get('video') as File | null;

    if (!file) {
      logger.warn('Upload without file', { ip });
      return NextResponse.json(
        { error: 'No video file provided' },
        { status: 400 }
      );
    }

    // Validate file
    const validation = validateVideoFile({
      name: file.name,
      type: file.type,
      size: file.size,
    });

    if (!validation.valid) {
      logger.warn('Invalid file upload attempt', {
        ip,
        filename: file.name,
        size: file.size,
        type: file.type,
        error: validation.error,
      });
      return NextResponse.json(
        { error: validation.error },
        { status: 400 }
      );
    }

    // Generate unique filename
    const uniqueId = uuidv4().substring(0, 8);
    const sanitizedName = sanitizeFilename(file.name);
    const ext = path.extname(sanitizedName);
    const baseName = path.basename(sanitizedName, ext);
    const filename = `${baseName}_${uniqueId}${ext}`;
    const filepath = path.join(UPLOAD_DIR, filename);

    // Read file buffer
    const bytes = await file.arrayBuffer();
    const buffer = Buffer.from(bytes);

    // Additional validation: check file magic bytes
    const magicBytes = buffer.slice(0, 12);
    if (!isValidVideoMagicBytes(magicBytes)) {
      logger.security('Invalid file magic bytes', {
        ip,
        filename: file.name,
        magicBytes: magicBytes.toString('hex'),
      });
      return NextResponse.json(
        { error: 'Invalid file format' },
        { status: 400 }
      );
    }

    // Write file
    await writeFile(filepath, buffer);

    // Check if we need to convert AVI to MP4 for browser playback
    let playableUrl = `/uploads/${filename}`;
    let playableFilename = filename;

    if (ext.toLowerCase() === '.avi') {
      const mp4Filename = `${baseName}_${uniqueId}.mp4`;
      const mp4Filepath = path.join(UPLOAD_DIR, mp4Filename);

      logger.info('Converting AVI to MP4', { input: filename, output: mp4Filename });

      const converted = await convertToMp4(filepath, mp4Filepath);
      if (converted) {
        playableUrl = `/uploads/${mp4Filename}`;
        playableFilename = mp4Filename;
        logger.info('Conversion successful', { mp4Filename });
      } else {
        logger.warn('Conversion failed, video may not play in browser', { filename });
      }
    }

    logger.request('POST', '/api/upload', {
      ip,
      statusCode: 200,
      duration: timer(),
      context: {
        filename,
        size: file.size,
        type: file.type,
      },
    });

    return NextResponse.json({
      success: true,
      filename,  // Original filename for inference
      video_url: playableUrl,  // Playable URL (MP4 if converted)
      video_info: {
        filename: file.name,
        size: file.size,
        type: file.type,
      },
    }, {
      headers: {
        'X-RateLimit-Remaining': String(rateLimit.remaining),
      },
    });
  } catch (error) {
    logger.error('Upload failed', {
      error: error instanceof Error ? error.message : 'Unknown error',
      ip,
    });

    return NextResponse.json(
      { error: 'Upload failed. Please try again.' },
      { status: 500 }
    );
  }
}

/**
 * Validate video file magic bytes
 */
function isValidVideoMagicBytes(buffer: Buffer): boolean {
  // MP4/MOV (ftyp)
  if (buffer.slice(4, 8).toString() === 'ftyp') return true;

  // AVI (RIFF)
  if (buffer.slice(0, 4).toString() === 'RIFF' &&
      buffer.slice(8, 12).toString() === 'AVI ') return true;

  // WebM/MKV (EBML)
  if (buffer[0] === 0x1a && buffer[1] === 0x45 &&
      buffer[2] === 0xdf && buffer[3] === 0xa3) return true;

  // Additional MP4 signatures
  if (buffer.slice(0, 3).toString('hex') === '000000') return true;

  return false;
}

// Configure max body size
export const config = {
  api: {
    bodyParser: false,
  },
};
