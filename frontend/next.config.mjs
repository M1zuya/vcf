/** @type {import('next').NextConfig} */
const nextConfig = {
  eslint: {
    ignoreDuringBuilds: true,
  },
  typescript: {
    ignoreBuildErrors: true,
  },
  images: {
    unoptimized: true,
  },
  allowedDevOrigins: ['http://10.82.1.239:3000', 'http://10.82.1.239:3002', 'http://10.82.1.239', 'http://localhost:3000', 'http://localhost:3002', 'http://localhost:3004'],
}

export default nextConfig
