import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Dell × Intel | Video Studio",
  description: "Translate video, preserve speaker voices, and talk with a live AI video assistant.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-ink-900 text-ink-200 antialiased">
        {children}
      </body>
    </html>
  );
}
