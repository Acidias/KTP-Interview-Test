import type { Metadata } from 'next';
import { Inter } from 'next/font/google';
import './globals.css';

const inter = Inter({ subsets: ['latin'] });

export const metadata: Metadata = {
  title: 'Human Action Recognition | Skeleton-v3',
  description: 'Advanced 3D CNN models for real-time skeleton-based action classification',
  keywords: ['action recognition', '3D CNN', 'skeleton', 'deep learning', 'KTH dataset'],
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className={inter.className}>{children}</body>
    </html>
  );
}
