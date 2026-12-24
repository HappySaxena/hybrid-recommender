import { z } from "zod";
import { useQuery } from "@tanstack/react-query";
const base = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(
  /\/$/,
  "",
);
export const product = z.object({
  product_id: z.string().regex(/^[\w-]{1,64}$/),
  title: z.string().transform((t) => t.trim() || "Untitled product"),
});
const ranked = product.extend({
  score: z.number(),
  explanations: z.array(z.string()),
  scores: z.record(z.string(), z.number()),
  contributions: z.record(z.string(), z.number()),
});
export type Product = z.infer<typeof product> & { explanations?: string[] };
export const categories = [
  "Skincare",
  "Makeup",
  "Haircare",
  "Fragrance",
  "Bath & Body",
  "Tools",
];
export const products = z.object({
  items: z.array(product),
  total: z.number().int().nonnegative(),
  offset: z.number(),
});
const list = z.object({ items: z.array(ranked) });
const status = z.object({ status: z.string() });
let creating: Promise<string> | undefined;
export async function read<T>(
  url: string,
  schema: z.ZodType<T>,
  init?: RequestInit,
) {
  const response = await fetch(url, {
    ...init,
    signal: AbortSignal.timeout(20000),
  });
  if (response.status === 401) throw new LostSession();
  if (!response.ok)
    throw Error(
      response.status === 404
        ? "Item unavailable."
        : response.status === 409
          ? "Session full. Reset your preferences."
          : "Could not load data. Check your connection.",
    );
  return schema.parse(await response.json());
}
export function session() {
  const token = localStorage.getItem("aura.token");
  if (token) return Promise.resolve(token);
  return (creating ??= read(
    base + "/sessions",
    z.object({ session_id: z.string().length(43) }),
    { method: "POST" },
  )
    .then((data) => {
      localStorage.setItem("aura.token", data.session_id);
      return data.session_id;
    })
    .finally(() => {
      creating = undefined;
    }));
}
class LostSession extends Error {}
async function post<T>(path: string, body: unknown, schema: z.ZodType<T>) {
  const token = await session();
  const attempt = (id: string) => read(base + path, schema, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: "Bearer " + id,
    },
    body: JSON.stringify(body),
  });
  try {
    return await attempt(token);
  } catch (error) {
    if (!(error instanceof LostSession)) throw error;
    if (localStorage.getItem("aura.token") === token) {
      localStorage.removeItem("aura.token");
      localStorage.removeItem("aura.history");
      window.dispatchEvent(new Event("aura:expired"));
    }
    return attempt(await session());
  }
}
export const api = {
  feedback: (body: unknown) => post("/feedback", body, status),
  reset: () => post("/sessions/reset", {}, status),
  feed: () => post("/recommendations", { k: 10 }, list),
  popular: () => read(base + "/popular", list),
  similar: (id: string) =>
    read(base + "/similar/" + encodeURIComponent(id), list),
  detail: (id: string) =>
    read(base + "/products/" + encodeURIComponent(id), product),
  search: (q: string, offset: number) =>
    read(
      base +
        "/products?" +
        new URLSearchParams({ q, offset: String(offset), limit: "12" }),
      products,
    ),
};
const meta = z.object({
  image: z
    .string()
    .regex(/^$|^https:\/\/m\.media-amazon\.com\/images\/I\/[\w.+%-]+\.jpg$/),
  description: z.string(),
  categories: z.array(z.string()),
});
export function useMeta(id: string) {
  const shard = Array.from(id).reduce((a, c) => a + c.charCodeAt(0), 0) % 128;
  return useQuery({
    queryKey: ["meta", shard],
    queryFn: () => read("/data/" + shard + ".json", z.record(z.string(), meta)),
    select: (data) => data[id],
  }).data;
}
