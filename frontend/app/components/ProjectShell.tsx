"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";

export function ProjectShell({children, title, description}: {children: ReactNode; title: string; description?: string}) {
  const path = usePathname();
  const links = [["/", "Translate"], ["/studio", "Library & editor"], ["/live", "Webcam"], ["/assistant", "AI assistant"], ["/avatar", "Portrait avatar"]];
  return <div className="project-app">
    <a className="project-skip" href="#workspace">Skip to workspace</a>
    <header className="project-header">
      <Link href="/" className="project-brand" aria-label="Dell and Intel video studio home"><span className="project-mark">D</span><strong>Dell Technologies</strong><span className="project-brand-divider"/><b>intel</b></Link>
      <span className="project-product">Video studio</span>
      <nav aria-label="Workspace navigation">{links.map(([href,label])=><Link key={href} href={href} aria-current={path===href?"page":undefined}>{label}</Link>)}</nav>
    </header>
    <main id="workspace" className="project-workspace" tabIndex={-1}>
      <div className="project-page-heading"><h1>{title}</h1>{description&&<p>{description}</p>}</div>
      {children}
    </main>
    <footer className="project-footer">AI-generated media · review before sharing.<Link href="/assistant">Open AI assistant <span aria-hidden="true">↗</span></Link></footer>
  </div>;
}
