import { useState } from "react";
import {
  BarChart,
  Bar,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import { useQuery } from "@tanstack/react-query";
import { z } from "zod";
import { read } from "./api";
import { State } from "./products";

const metric = z.object({
  model: z.string(),
  segment: z.string(),
  users: z.number(),
  precision: z.number(),
  recall: z.number(),
  ndcg: z.number(),
  coverage: z.number(),
});
const study = z.object({
  metrics: metric.array(),
  latency: z.array(
    z.object({
      model: z.string(),
      segment: z.string(),
      p50_ms: z.number(),
      p95_ms: z.number(),
    }),
  ),
  weights: z.record(z.string(), z.number()),
});
const names: Record<string, string> = {
  popularity: "Popularity",
  content: "Content",
  item_cf: "Item CF",
  bpr: "BPR",
  hybrid: "Hybrid",
};
const measures = {
  ndcg: "NDCG@10",
  precision: "Precision@10",
  recall: "Recall@10",
  coverage: "Coverage",
};
function Chart({ data }: { data: { name: string; value: number }[] }) {
  return (
    <ResponsiveContainer width="100%" height={234}>
      <BarChart data={data} layout="vertical" margin={{ left: 2, right: 10 }}>
        <CartesianGrid horizontal={false} stroke="#ffffff19" />
        <XAxis type="number" fontSize={10} stroke="#b4c4bc" />
        <YAxis
          type="category"
          dataKey="name"
          width={96}
          fontSize={12}
          stroke="#deeae3"
          tickLine={false}
          axisLine={false}
        />
        <Tooltip
          cursor={{ fill: "#ffffff0d" }}
          contentStyle={{ background: "#18382f", border: "none" }}
        />
        <Bar
          dataKey="value"
          fill="#a8dbbf"
          radius={[0, 5, 5, 0]}
          isAnimationActive={false}
        />
      </BarChart>
    </ResponsiveContainer>
  );
}
export default function Insights() {
  const [segment, set] = useState("all");
  const [field, measure] = useState<keyof typeof measures>("ndcg");
  const query = useQuery({
    queryKey: ["study"],
    queryFn: () => read("/data/study.json", study),
  });
  const data = query.data;
  const rows = data?.metrics.filter((r) => r.segment === segment) || [];
  const hybrid = rows.find((r) => r.model === "hybrid");
  return (
    <section className="page study">
      <div className="eyebrow">Offline test · All_Beauty</div>
      <h1>Model insights</h1>
      <p>
        Frozen evaluation on historical reviews. These figures do not measure
        live engagement.
      </p>
      <State query={query}>
        {data && hybrid && (
          <>
            <div className="filters">
              {["all", "warm", "cold"].map((s) => (
                <button
                  key={s}
                  aria-pressed={segment === s}
                  onClick={() => set(s)}
                >
                  {s === "all"
                    ? "All users"
                    : s === "cold"
                      ? "Cold start"
                      : "Known users"}
                </button>
              ))}
              <span>{hybrid.users.toLocaleString()} users · Hybrid</span>
            </div>
            <div className="stats">
              {(Object.keys(measures) as (keyof typeof measures)[]).map((k) => (
                <button
                  key={k}
                  aria-pressed={field === k}
                  onClick={() => measure(k)}
                >
                  {measures[k]}
                  <strong>
                    {k === "coverage"
                      ? (100 * hybrid[k]).toFixed(3) + "%"
                      : hybrid[k].toFixed(6)}
                  </strong>
                </button>
              ))}
            </div>
            <div className="plots">
              <article>
                <h2>Model comparison</h2>
                <p>{measures[field]} · raw values</p>
                <Chart
                  data={rows
                    .filter((r) => names[r.model])
                    .map((r) => ({ name: names[r.model], value: r[field] }))}
                />
              </article>
              <article>
                <h2>Ablation study</h2>
                <p>{measures[field]} · fixed weight ratios</p>
                <Chart
                  data={rows
                    .filter(
                      (r) =>
                        r.model === "hybrid" || r.model.startsWith("without"),
                    )
                    .map((r) => ({
                      name:
                        r.model === "hybrid"
                          ? "Full hybrid"
                          : "No " + names[r.model.slice(8)],
                      value: r[field],
                    }))}
                />
              </article>
              <article>
                <h2>Hybrid weights</h2>
                <p>Reciprocal rank fusion · 10 candidates per source</p>
                {Object.entries(data.weights).map(([s, w]) => (
                  <div className="weight" key={s}>
                    {names[s]}
                    <meter min={0} max={1} value={w} />
                    {w * 100}%
                  </div>
                ))}
              </article>
              <article>
                <h2>CPU inference</h2>
                <p>Milliseconds · 200 requests per segment · K = 10</p>
                <table>
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Known</th>
                      <th>Cold</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(names).map(([s, label]) => (
                      <tr key={s}>
                        <td>{label}</td>
                        {["warm", "cold"].map((g) => {
                          const v = data.latency.find(
                            (r) => r.model === s && r.segment === g,
                          );
                          return (
                            <td key={g}>
                              {v?.p50_ms.toFixed(3)} / {v?.p95_ms.toFixed(3)}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p>Median / p95 · excludes HTTP</p>
              </article>
            </div>
            <h2>What cold start changes</h2>
            <p>
              20,818 of 21,913 users had no training history. All five models
              returned popularity for those users. Removing it left cold lists
              empty. Content narrowly led the full hybrid on overall test
              NDCG@10.
            </p>
          </>
        )}
      </State>
    </section>
  );
}
