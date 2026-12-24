import { useEffect, useRef, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import {
  ArrowLeft,
  ArrowRight,
  Heart,
  ThumbsDown,
  Eye,
  Star,
  Sparkles,
  X,
  Flower2,
  ArrowUpRight,
} from "lucide-react";
import { motion } from "framer-motion";
import { useQuery } from "@tanstack/react-query";
import { api, useMeta, type Product } from "./api";
import { useSession } from "./session";

export function Picture({ p }: { p: Product }) {
  const info = useMeta(p.product_id);
  const [error, set] = useState(false);
  const [ready, show] = useState(false);
  return (
    <div className="picture">
      {info?.image && !error ? (
        <img
          className={ready ? "ready" : ""}
          onLoad={() => show(true)}
          loading="lazy"
          referrerPolicy="no-referrer"
          alt={p.title}
          src={info.image}
          onError={() => set(true)}
        />
      ) : (
        <span className="fallback">
          <Flower2 size={52} strokeWidth={1} />
          {info?.categories[0] || "Beauty"}
        </span>
      )}
    </div>
  );
}
export function Controls({
  p,
  heart = false,
}: {
  p: Product;
  heart?: boolean;
}) {
  const { history, send } = useSession();
  const e = history[p.product_id];
  const liked = e?.action === "like";
  const like = (
    <motion.button
      whileTap={{ scale: 0.8 }}
      className="like"
      aria-label={liked ? "In favourites" : "Like product"}
      aria-pressed={liked}
      onClick={() => {
        if (!liked) void send(p, "like");
      }}
    >
      <Heart size={18} fill={liked ? "currentColor" : "none"} />
    </motion.button>
  );
  if (heart) return like;
  return (
    <div className="controls">
      <div className="stars" aria-label="Your rating">
        {[1, 2, 3, 4, 5].map((n) => (
          <button
            key={n}
            aria-label={"Rate " + n + " stars"}
            aria-pressed={e?.rating === n}
            onClick={() => send(p, "rating", n)}
          >
            <Star
              size={17}
              fill={(e?.rating || 0) >= n ? "currentColor" : "none"}
            />
          </button>
        ))}
      </div>
      <button
        aria-label="Dislike product"
        aria-pressed={e?.action === "dislike"}
        onClick={() => send(p, "dislike")}
      >
        <ThumbsDown size={17} />
      </button>
      {like}
    </div>
  );
}
export function Card({ p }: { p: Product }) {
  const { open } = useSession();
  return (
    <article className="card">
      <div className="photo">
        <Link
          state={{ reason: p.explanations }}
          to={"/product/" + p.product_id}
        >
          <Picture p={p} />
        </Link>
        <Controls p={p} heart />
        <button
          className="peek"
          aria-label="Quick view"
          onClick={() => open(p)}
        >
          <Eye size={16} />
          <span>Quick view</span>
        </button>
      </div>
      <Link
        className="title"
        title={p.title}
        to={"/product/" + p.product_id}
        state={{ reason: p.explanations }}
      >
        {p.title}
      </Link>
      {p.explanations?.length ? (
        <small>
          <Sparkles size={13} />
          {p.explanations.join(" ")}
        </small>
      ) : null}
      <Controls p={p} />
    </article>
  );
}
type Load = {
  isPending: boolean;
  isError: boolean;
  refetch: () => unknown;
  error: Error | null;
};
export function State({
  query,
  children,
}: {
  query: Load;
  children: ReactNode;
}) {
  if (query.isPending)
    return <div className="skeleton" aria-label="Loading" role="status" />;
  if (query.isError)
    return (
      <div className="empty" role="alert">
        {query.error?.message.slice(0, 80)}{" "}
        <button onClick={() => query.refetch()}>Try again</button>
      </div>
    );
  return children;
}
export function Grid({ items }: { items: Product[] }) {
  if (!items.length)
    return (
      <p className="empty">
        No products here yet. Try another search or explore the catalogue.
      </p>
    );
  return (
    <div className="grid">
      {items.map((p) => (
        <Card key={p.product_id} p={p} />
      ))}
    </div>
  );
}
export function Shelf({
  title,
  items = [],
  query,
  label,
}: {
  title: string;
  items?: Product[];
  query?: Load;
  label?: string;
}) {
  const rail = useRef<HTMLDivElement>(null);
  function move(direction: number) {
    const el = rail.current!;
    el.scrollBy({ left: direction * (el.children[0].clientWidth + 20) });
  }
  const cards = items.length ? (
    <motion.div
      initial={{ opacity: 0.3 }}
      animate={{ opacity: 1 }}
      key={items.map((p) => p.product_id).join()}
      className="rail"
      ref={rail}
    >
      {items.map((p) => (
        <Card key={p.product_id} p={p} />
      ))}
    </motion.div>
  ) : (
    <p className="empty">
      No matches to show yet. <Link to="/catalogue">Browse all products</Link>
    </p>
  );
  return (
    <section className="shelf" aria-label={title}>
      <div className="heading">
        <div>
          {label && (
            <div className="eyebrow">
              <Sparkles size={15} />
              {label}
            </div>
          )}
          <h2>{title}</h2>
        </div>
        {items.length > 1 && (
          <div className="arrows">
            <button aria-label="Previous products" onClick={() => move(-1)}>
              <ArrowLeft />
            </button>
            <button aria-label="Next products" onClick={() => move(1)}>
              <ArrowRight />
            </button>
          </div>
        )}
      </div>
      {query ? <State query={query}>{cards}</State> : cards}
    </section>
  );
}
export function Dialog({
  children,
  close,
  title,
}: {
  children: ReactNode;
  close: () => void;
  title: string;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const el = ref.current!;
    el.showModal();
    return () => el.close();
  }, []);
  return (
    <dialog
      ref={ref}
      aria-label={title}
      onCancel={close}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
    >
      <div className="modal">
        <button className="close" aria-label="Close" onClick={close}>
          <X />
        </button>
        {children}
      </div>
    </dialog>
  );
}
export function Detail({ p, close }: { p: Product; close?: () => void }) {
  const { send } = useSession();
  const info = useMeta(p.product_id);
  const viewed = useRef("");
  useEffect(() => {
    if (viewed.current !== p.product_id) {
      viewed.current = p.product_id;
      void send(p, "view");
    }
  }, [p, send]);
  return (
    <section className="detail">
      <Picture key={p.product_id} p={p} />
      <div>
        <div className="eyebrow">
          {info?.categories.join(" · ") || "Beauty collection"}
        </div>
        <h1>{p.title}</h1>
        {p.explanations?.map((r) => (
          <small key={r}>
            <Sparkles size={16} />
            {r}
          </small>
        ))}
        <p>
          {info?.description || "No description available for this product."}
        </p>
        <div className="eyebrow">Your preferences</div>
        <Controls p={p} />
        {close ? (
          <Link
            className="btn dark"
            onClick={close}
            to={"/product/" + p.product_id}
          >
            View product <ArrowUpRight size={17} />
          </Link>
        ) : (
          <small>Product ID · {p.product_id}</small>
        )}
      </div>
    </section>
  );
}
export function ProductPage({
  id,
  reasons,
}: {
  id: string;
  reasons?: string[];
}) {
  const item = useQuery({
    queryKey: ["product", id],
    queryFn: () => api.detail(id),
  });
  const related = useQuery({
    queryKey: ["similar", id],
    queryFn: () => api.similar(id),
  });
  return (
    <>
      <Link to="/catalogue" className="back">
        <ArrowLeft size={16} /> Catalogue
      </Link>
      <State query={item}>
        {item.data && <Detail p={{ ...item.data, explanations: reasons }} />}
      </State>
      <Shelf
        title="You might also like"
        items={related.data?.items}
        query={related}
      />
    </>
  );
}
