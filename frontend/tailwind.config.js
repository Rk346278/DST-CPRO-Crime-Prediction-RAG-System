/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        dark: {
          900: '#0a0a0a',
          800: '#171717',
          700: '#262626',
        },
        brand: {
          500: '#00f2fe',
          600: '#4facfe',
        }
      }
    }
  },
  plugins: []
}
