import { lazy, Suspense, useState, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  BrowserRouter,
  HashRouter,
  Routes,
  Route,
  Link,
  NavLink,
  useNavigate,
  useLocation,
  useParams,
  useSearchParams,
} from "react-router-dom";
import { MotionConfig } from "framer-motion";
import {
  QueryClient,
  QueryClientProvider,
  useQuery,
} from "@tanstack/react-query";
import {
  Heart,
  Search,
  ArrowRight,
  ArrowLeft,
  SlidersHorizontal,
  Sparkles,
  Check,
  RotateCcw,
  UserRound,
  ChartNoAxesColumn,
} from "lucide-react";
import { api, read, product, categories, type Product } from "./api";
import { Provider, useSession } from "./session";
import {
  Dialog,
  Detail,
  ProductPage,
  Grid,
  Picture,
  State,
  Shelf,
} from "./products";
import "@fontsource-variable/dm-sans";
import "@fontsource/cormorant-garamond/latin-500.css";
import "@fontsource/cormorant-garamond/latin-500-italic.css";
import "@fontsource/cormorant-garamond/latin-600.css";
import "./style.css";

const demo = import.meta.env.MODE === "pages";
const Router = demo ? HashRouter : BrowserRouter;
const Insights = lazy(() => import("./Insights"));
const client = new QueryClient({
  defaultOptions: {
    queries: { staleTime: 120000, retry: false, refetchOnWindowFocus: false },
  },
});
const popular = { queryKey: ["popular"], queryFn: api.popular };
function Brand() {
  return (
    <Link className="brand" to="/">
      <svg
        width="37"
        height="39"
        viewBox="0 0 40 40"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.45"
        aria-hidden="true"
      >
        {[-62, -32, 0, 32, 62].map((a) => (
          <path
            key={a}
            transform={"rotate(" + a + " 20 34)"}
            d={
              a === 0
                ? "M20 34 Q7 20 20 3 Q33 20 20 34Z"
                : "M20 34 Q10 22 20 11 Q30 22 20 34Z"
            }
          />
        ))}
      </svg>
      AuraDiscover
    </Link>
  );
}
function SearchBox() {
  const go = useNavigate();
  const [params] = useSearchParams();
  return (
    <form
      className="search"
      role="search"
      onSubmit={(e) => {
        e.preventDefault();
        const q =
          new FormData(e.currentTarget).get("q")?.toString().trim() || "";
        go("/catalogue?q=" + encodeURIComponent(q));
      }}
    >
      <button aria-label="Search">
        <Search size={19} />
      </button>
      <input
        type="search"
        name="q"
        key={params.get("q")}
        defaultValue={params.get("q") || ""}
        placeholder="Search products..."
        maxLength={80}
        aria-label="Search products"
      />
    </form>
  );
}
function Header({ profile }: { profile: () => void }) {
  const { history } = useSession();
  return (
    <header>
      <div className="wrap bar">
        <Brand />
        <nav>
          <NavLink to="/">Discover</NavLink>
          <NavLink to="/catalogue">Catalogue</NavLink>
          <NavLink to="/insights">
            <ChartNoAxesColumn size={16} /> Insights
          </NavLink>
        </nav>
        <SearchBox />
        <Link className="saved" aria-label="Favourites" to="/saved">
          <Heart size={22} />
          {Object.values(history).some((p) => p.action === "like") && <i />}
        </Link>
        <button className="user" onClick={profile} aria-label="Preferences">
          <UserRound size={19} />
        </button>
      </div>
    </header>
  );
}
function Preferences({ close }: { close: () => void }) {
  const options = useQuery(popular);
  const { history, send, reset } = useSession();
  const [picks, set] = useState<Product[]>([]);
  const [busy, lock] = useState(false);
  const [confirm, ask] = useState(false);
  const go = useNavigate();
  async function save() {
    lock(true);
    for (const item of picks)
      if (!(await send(item, "like"))) {
        lock(false);
        return;
      }
    close();
    go("/#feed");
  }
  return (
    <div className="prefs">
      <div className="eyebrow">
        <Sparkles size={15} /> Personalise your feed
      </div>
      <h2>What catches your eye?</h2>
      <p>Select products you like to shape your recommendations.</p>
      <State query={options}>
        <div className="picks">
          {options.data?.items.map((p) => {
            const liked = history[p.product_id]?.action === "like";
            const active = liked || picks.includes(p);
            return (
              <button
                key={p.product_id}
                disabled={liked || busy}
                aria-pressed={active}
                onClick={() =>
                  set(active ? picks.filter((x) => x !== p) : [...picks, p])
                }
              >
                <Picture p={p} />
                <span className="title">{p.title}</span>
                {active && <Check />}
              </button>
            );
          })}
        </div>
      </State>
      <div className="actions">
        <button disabled={busy} className="btn dark" onClick={save}>
          {busy ? "Saving…" : "Show my picks"}
          <ArrowRight size={17} />
        </button>
        <button
          disabled={busy}
          onClick={async () => {
            if (!confirm) {
              ask(true);
              return;
            }
            lock(true);
            if (await reset()) close();
            lock(false);
          }}
        >
          <RotateCcw size={15} />
          {confirm ? "Confirm reset" : "Reset preferences"}
        </button>
      </div>
    </div>
  );
}
function Home({ profile }: { profile: () => void }) {
  const { history } = useSession();
  const feed = useQuery({ queryKey: ["feed"], queryFn: api.feed });
  const top = useQuery(popular);
  const recent = Object.values(history)
    .filter((p) => p.viewed)
    .sort((a, b) => b.viewed! - a.viewed!)
    .slice(0, 10);
  return (
    <>
      <section className="hero">
        <div className="eyebrow">
          <span />
          Your personal beauty edit
        </div>
        <h1>
          Discover your
          <br />
          next <em>favourite.</em>
        </h1>
        <p>Beauty picks tailored to your taste, refined with every like.</p>
        <div className="actions">
          <button className="btn" onClick={profile}>
            Personalise my feed <ArrowRight size={18} />
          </button>
          <Link to="/catalogue">Explore all</Link>
        </div>
      </section>
      <section className="categories" aria-label="Discover by category">
        {categories.map((c, i) => (
          <Link key={c} to={"/catalogue?category=" + i}>
            <span
              style={{
                backgroundPosition:
                  (i % 3) * 50 + "% " + (i > 2 ? 100 : 0) + "%",
              }}
            />
            {c}
          </Link>
        ))}
      </section>
      <div id="feed">
        <Shelf
          title="Recommended for You"
          label="Your edit"
          query={feed}
          items={feed.data?.items}
        />
      </div>
      <Shelf
        title={demo ? "Featured picks" : "Popular picks"}
        items={top.data?.items}
        query={top}
      />
      {recent.length > 0 && <Shelf title="Recently viewed" items={recent} />}
    </>
  );
}
function Catalogue() {
  const [params, set] = useSearchParams();
  const index = Number(params.get("category") ?? -1);
  const category = categories[index];
  const page = Math.max(
    1,
    Math.min(8334, parseInt(params.get("page") || "1") || 1),
  );
  const q = (params.get("q") || "").slice(0, 80);
  const offset = (page - 1) * 12;
  const query = useQuery({
    queryKey: ["catalogue", q, category, page],
    queryFn: async () => {
      if (!category) return api.search(q, offset);
      const all = await client.fetchQuery({
        queryKey: ["category", index],
        queryFn: () =>
          read("/data/category-" + index + ".json", product.array()),
      });
      const matches = all.filter((p) =>
        (p.title + " " + p.product_id).toLowerCase().includes(q.toLowerCase()),
      );
      return {
        items: matches.slice(offset, offset + 12),
        total: matches.length,
        offset,
      };
    },
  });
  const total = query.data?.total || 0;
  return (
    <section className="page">
      <div className="eyebrow">The beauty directory</div>
      <h1>{q ? "Results for “" + q + "”" : "Product catalogue"}</h1>
      <div className="filters">
        <SlidersHorizontal size={17} />
        {["All", ...categories].map((c, i) => (
          <button
            key={c}
            aria-pressed={category ? i - 1 === index : i === 0}
            onClick={() => set(i ? { category: String(i - 1), q } : { q })}
          >
            {c}
          </button>
        ))}
        <span>{total.toLocaleString()} products</span>
      </div>
      <State query={query}>
        <Grid items={query.data?.items || []} />
      </State>
      <div className="pagination">
        <button
          aria-label="Previous page"
          disabled={page === 1}
          onClick={() => {
            params.set("page", String(page - 1));
            set(params);
          }}
        >
          <ArrowLeft />
        </button>
        {page} / {Math.max(1, Math.ceil(total / 12))}
        <button
          aria-label="Next page"
          disabled={page * 12 >= total}
          onClick={() => {
            params.set("page", String(page + 1));
            set(params);
          }}
        >
          <ArrowRight />
        </button>
      </div>
    </section>
  );
}
function Saved() {
  const { history } = useSession();
  return (
    <section className="page">
      <h1>Your favourites</h1>
      <Grid items={Object.values(history).filter((p) => p.action === "like")} />
    </section>
  );
}
function ProductRoute() {
  const { id } = useParams();
  const { state } = useLocation();
  return <ProductPage key={id} id={id!} reasons={state?.reason} />;
}
function App() {
  const location = useLocation();
  const [modal, open] = useState<Product | "prefs" | null>(null);
  const close = () => open(null);
  const profile = () => open("prefs");
  useEffect(() => {
    close();
    if (location.hash === "#feed")
      document.getElementById("feed")?.scrollIntoView();
    else window.scrollTo(0, 0);
  }, [location]);
  return (
    <Provider open={open}>
      <div className={location.pathname === "/insights" ? "night" : ""}>
        <Header profile={profile} />
        <main className="wrap">
          {demo && (
            <div style={{ textAlign: "center", padding: 10 }}>
              Interactive demo · Fictional products · Recommendations run in
              your browser
            </div>
          )}
          <Routes>
            <Route path="/" element={<Home profile={profile} />} />
            <Route path="/catalogue" element={<Catalogue />} />
            <Route path="/saved" element={<Saved />} />
            <Route path="/product/:id" element={<ProductRoute />} />
            <Route
              path="/insights"
              element={
                <Suspense fallback={<div className="skeleton" />}>
                  <Insights />
                </Suspense>
              }
            />
            <Route path="*" element={<Link to="/">Return to Discover</Link>} />
          </Routes>
        </main>
        <footer className="wrap">
          <Brand />
          <Link to="/insights">Model insights ↗</Link>
        </footer>
      </div>
      {modal && (
        <Dialog
          title={modal === "prefs" ? "Preferences" : "Quick view"}
          close={close}
        >
          {modal === "prefs" ? (
            <Preferences close={close} />
          ) : (
            <Detail p={modal} close={close} />
          )}
        </Dialog>
      )}
    </Provider>
  );
}
createRoot(document.getElementById("root")!).render(
  <QueryClientProvider client={client}>
    <MotionConfig reducedMotion="user">
      <Router>
        <App />
      </Router>
    </MotionConfig>
  </QueryClientProvider>,
);
