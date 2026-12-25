import { z } from "zod";

export const categories = [
  "Skincare",
  "Makeup",
  "Haircare",
  "Fragrance",
  "Bath & Body",
  "Tools",
];
const collections = ["Willow", "Dusk", "Linen", "Amber", "Pearl", "Juniper"];
const types = [
  [
    "Face Mist",
    "Night Cream",
    "Gel Cleanser",
    "Day Serum",
    "Toner",
    "Eye Balm",
  ],
  ["Lip Tint", "Blush", "Gloss", "Brow Gel", "Mascara", "Highlighter"],
  [
    "Shampoo",
    "Conditioner",
    "Curl Cream",
    "Hair Mask",
    "Hair Oil",
    "Scalp Serum",
  ],
  [
    "Eau de Parfum",
    "Travel Mist",
    "Perfume Oil",
    "Solid Perfume",
    "Eau de Toilette",
    "Roll On",
  ],
  [
    "Body Butter",
    "Bath Salts",
    "Hand Cream",
    "Shower Gel",
    "Body Scrub",
    "Bar Soap",
  ],
  [
    "Powder Brush",
    "Travel Comb",
    "Satin Headband",
    "Blending Sponge",
    "Detangling Brush",
    "Facial Roller",
  ],
];
export const product = z.object({ product_id: z.string(), title: z.string() });
export type Product = z.infer<typeof product> & { explanations?: string[] };
const catalogue = collections.flatMap((name, i) =>
  categories.map((category, j) => ({
    product_id: "demo-" + i + "-" + j,
    title: name + " " + types[j][i],
    category,
    name,
  })),
);
function lookup(id: string) {
  const item = catalogue.find((p) => p.product_id === id);
  if (!item) throw Error("Item unavailable.");
  return item;
}
export function useMeta(id: string) {
  const p = lookup(id);
  const i = categories.indexOf(p.category);
  const color = [
    "#cfe7de",
    "#f5d9db",
    "#eadcc6",
    "#dad8ed",
    "#f6e7ca",
    "#dce3ee",
  ][i];
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240"><rect width="240" height="240" fill="${color}"/><circle cx="120" cy="120" r="93" fill="white" opacity=".42"/><g fill="#22483c" text-anchor="middle" font-family="Georgia,serif"><text x="120" y="93" font-size="48">✳</text><text x="120" y="138" font-size="28">${p.name}</text><text x="120" y="164" font-size="13">${p.category.replace("&", "&amp;")}</text></g></svg>`;
  return {
    image: "data:image/svg+xml," + encodeURIComponent(svg),
    categories: [p.category],
    description:
      p.title + " from the " + p.name + " collection. Fictional demo product.",
  };
}
export async function read<T>(url: string, schema: z.ZodType<T>) {
  const index = Number(url.match(/category-(\d+)/)?.[1]);
  return schema.parse(
    catalogue.filter((p) => p.category === categories[index]),
  );
}
export async function session() {
  localStorage.setItem("aura.token", "demo");
  return "demo";
}
const historySchema = z.record(
  z.string(),
  z.object({ action: z.string().optional(), rating: z.number().optional() }),
);
function preferences() {
  try {
    return historySchema.parse(
      JSON.parse(localStorage.getItem("aura.history") || "{}"),
    );
  } catch {
    return {};
  }
}
function rank(seed?: string) {
  const history = seed
    ? { [seed]: { action: "like", rating: 5 } }
    : preferences();
  const signals = catalogue.filter((p) => history[p.product_id]);
  return {
    items: catalogue
      .filter((p) => !history[p.product_id])
      .map((p) => {
        let score = 0;
        for (const s of signals) {
          const h = history[s.product_id];
          const weight =
            h.action === "like"
              ? 2
              : h.action === "dislike"
                ? -2
                : h.action === "rating"
                  ? (h.rating ?? 3) - 3
                  : 0.25;
          score +=
            weight *
            (s.category === p.category ? 2 : s.name === p.name ? 1 : 0);
        }
        return {
          ...p,
          score,
          explanations: [
            score > 0
              ? "Related category or collection"
              : "Explore this collection",
          ],
        };
      })
      .sort((a, b) => b.score - a.score)
      .slice(0, 10),
  };
}
export const api = {
  feedback: async (body: unknown) => ({ status: body ? "ok" : "empty" }),
  reset: async () => ({ status: "ok" }),
  feed: async () => rank(),
  popular: async () => ({
    items: catalogue.filter((_, i) => i % 7 === 0 || i % 7 === 3),
  }),
  similar: async (id: string) => rank(id),
  detail: async (id: string) => lookup(id),
  search: async (q: string, offset: number) => {
    const items = catalogue.filter((p) =>
      (p.title + " " + p.category).toLowerCase().includes(q.toLowerCase()),
    );
    return {
      items: items.slice(offset, offset + 12),
      total: items.length,
      offset,
    };
  },
};
