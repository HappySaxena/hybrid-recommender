import {
  createContext,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";
import { useQueryClient } from "@tanstack/react-query";
import { api, session, type Product, product } from "./api";
import { z } from "zod";
const entry = product.extend({
  action: z.enum(["like", "dislike", "rating"]).optional(),
  rating: z.number().optional(),
  viewed: z.number().optional(),
});
type Entry = z.infer<typeof entry>;
type History = Record<string, Entry>;
type Action = "like" | "dislike" | "rating" | "view";
type State = {
  history: History;
  send: (p: Product, a: Action, rating?: number) => Promise<boolean>;
  reset: () => Promise<boolean>;
  open: (p: Product) => void;
};
const Context = createContext<State | null>(null);
export const useSession = () => useContext(Context)!;
function previous(): History {
  try {
    return z
      .record(z.string(), entry)
      .parse(JSON.parse(localStorage.getItem("aura.history") || "{}"));
  } catch {
    return {};
  }
}
let queue = Promise.resolve();
function enqueue(fn: () => Promise<boolean>) {
  const result = queue.then(fn);
  queue = result.then(
    () => {},
    () => {},
  );
  return result;
}
export function Provider({
  children,
  open,
}: {
  children: ReactNode;
  open: State["open"];
}) {
  const [history, set] = useState(previous);
  const [message, notify] = useState("");
  const cache = useQueryClient();
  useEffect(() => {
    const expire = () => {
      set({});
      notify("Your previous session expired. Starting fresh.");
      cache.invalidateQueries({queryKey:["feed"],refetchType:"none"});
    };
    window.addEventListener("aura:expired", expire);
    return () => window.removeEventListener("aura:expired", expire);
  }, [cache]);
  useEffect(() => {
    session().catch(() =>
      notify("Could not start a session. Is the API running?"),
    );
  }, []);
  useEffect(() => {
    if (message) {
      const t = setTimeout(() => notify(""), 3500);
      return () => clearTimeout(t);
    }
  }, [message]);
  function change(task: (h: History) => Promise<string | undefined>) {
    return enqueue(async () => {
      try {
        const h = previous();
        const text = await task(h);
        if (text === undefined) return true;
        localStorage.setItem("aura.history", JSON.stringify(h));
        set(h);
        if (text) notify(text);
        await cache.invalidateQueries({ queryKey: ["feed"] });
        return true;
      } catch (e) {
        notify(e instanceof Error ? e.message.slice(0, 100) : "Could not save");
        return false;
      }
    });
  }
  function send(p: Product, action: Action, rating?: number) {
    return change(async (h) => {
      const id = p.product_id;
      if (action === "view" && h[id]?.viewed) return;
      const token = await session();
      await api.feedback({ product_id: id, action, rating });
      if (token !== localStorage.getItem("aura.token"))
        Object.keys(h).forEach((key) => delete h[key]);
      const old = h[id] || { product_id: id, title: p.title };
      h[id] =
        action === "view"
          ? { ...old, viewed: Date.now() }
          : { ...old, action, rating };
      return action === "view"
        ? ""
        : action === "like"
          ? "Saved to favourites"
          : action === "dislike"
            ? "Preference saved"
            : "Your rating was saved";
    });
  }
  function reset() {
    return change(async (h) => {
      await api.reset();
      Object.keys(h).forEach((k) => delete h[k]);
      return "Preferences reset";
    });
  }
  return (
    <Context.Provider value={{ history, send, reset, open }}>
      {children}
      <div role="status" className={message ? "toast" : ""}>
        {message}
      </div>
    </Context.Provider>
  );
}
