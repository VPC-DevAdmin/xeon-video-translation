"use client";
import "./product-card.css";

/** Products the persona recommended, with where they are: shown while it talks about them.
 *  The floor plan comes from the persona's store (/api/assistant/store); the aisle holding
 *  each product is highlighted. */
export type Product = { sku: string; name: string; size: string; price: number; department: string; aisle: string; bay: number; location: string; stock: number };
export type Place = { aisle: string; department: string };
export type Fact = { id: string; name: string; kind: string; status: string; specs: Record<string, string>; source?: string | null };
export type Recommendation = { items: Product[]; aisles: Place[]; facts?: Fact[] };
export type StoreLayout = {
  width: number; height: number;
  aisles: { id: string; label: string; x: number; y: number; w: number; h: number }[];
  areas: { label: string; x: number; y: number; w: number; h: number }[];
  entrance: { label: string; x: number; y: number };
};

function section(aisle: string): string {
  if (/^G/.test(aisle)) return `Garden center ${aisle}`;
  if (/^L/.test(aisle)) return `Lumber yard ${aisle}`;
  return `Aisle ${aisle}`;
}

function where(product: Product): string {
  return `${section(product.aisle)} · Bay ${product.bay}`;
}

function StoreMap({ layout, aisles }: { layout: StoreLayout; aisles: string[] }) {
  const lit = new Set(aisles);
  return <svg className="product-card-map" viewBox={`0 0 ${layout.width} ${layout.height}`} role="img" aria-label={`Store map with ${aisles.map(a => `aisle ${a}`).join(" and ")} highlighted`}>
    {layout.areas.map(area => <g key={area.label}>
      <rect x={area.x} y={area.y} width={area.w} height={area.h} rx={1.2} className="product-card-area" />
      <text x={area.x + area.w / 2} y={area.y + (area.label === "Checkout" ? area.h / 2 + 1.2 : area.h + 3.2)} className="product-card-area-label">{area.label}</text>
    </g>)}
    {layout.aisles.map(aisle => <g key={aisle.id}>
      <rect x={aisle.x} y={aisle.y} width={aisle.w} height={aisle.h} rx={0.6} className={lit.has(aisle.id) ? "product-card-aisle is-lit" : "product-card-aisle"} />
      {(lit.has(aisle.id) || !/^[GL]/.test(aisle.id)) && <text x={aisle.x + aisle.w / 2} y={aisle.y - 1.2} className={lit.has(aisle.id) ? "product-card-aisle-label is-lit" : "product-card-aisle-label"}>{aisle.id}</text>}
    </g>)}
    <path d={`M ${layout.entrance.x - 3} ${layout.entrance.y} h 6`} className="product-card-entrance" />
    <text x={layout.entrance.x} y={layout.entrance.y - 1.5} className="product-card-area-label">You are here</text>
  </svg>;
}

export default function ProductCard({ recommendation, layout, notice }: { recommendation: Recommendation | null; layout: StoreLayout | null; notice?: string | null }) {
  const products = recommendation?.items ?? [];
  const places = recommendation?.aisles ?? [];
  const facts = recommendation?.facts ?? [];
  if (facts.length) return <aside className="product-card" aria-live="polite" aria-label="Products mentioned">
    <div className="product-card-head"><span className="product-card-dot" />{facts.length > 1 ? "Products mentioned" : "Product mentioned"}</div>
    {facts.map(fact => <div className="product-card-item" key={fact.id}>
      <p className="product-card-name">{fact.name}</p>
      <p className="product-card-meta">{fact.kind}{fact.status && fact.status !== "current" ? ` · ${fact.status}` : ""}</p>
      {Object.keys(fact.specs).length > 0 && <dl className="product-card-specs">{Object.entries(fact.specs).map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>}
      {fact.source && <a className="product-card-link" href={fact.source} target="_blank" rel="noreferrer">Source</a>}
    </div>)}
  </aside>;
  if (!products.length && !places.length) return null;
  const lit = products.length ? products.map(p => p.aisle) : places.map(p => p.aisle);
  return <aside className="product-card" aria-live="polite" aria-label="Where to find it">
    <div className="product-card-head"><span className="product-card-dot" />Where to find it</div>
    {!products.length && places.map(place => <div className="product-card-item" key={place.aisle}>
      <p className="product-card-name">{place.department}</p>
      <p className="product-card-where">{section(place.aisle)}</p>
    </div>)}
    {products.map(product => <div className="product-card-item" key={product.sku}>
      <p className="product-card-name">{product.name}</p>
      <p className="product-card-meta">{product.size} · ${product.price.toFixed(2)} · <span className={product.stock ? "is-in" : "is-out"}>{product.stock ? `${product.stock} in stock` : "Out of stock"}</span></p>
      <p className="product-card-where">{where(product)}</p>
    </div>)}
    {layout && <StoreMap layout={layout} aisles={lit} />}
    {notice && <p className="product-card-notice">{notice}</p>}
  </aside>;
}
