export default function DemoInsights() {
  return (
    <section className="wrap" style={{ paddingBlock: 64, minHeight: "65vh" }}>
      <h1>How your edit works</h1>
      <p>
        This demo uses 36 fictional products. A category match counts twice as
        much as a collection match. Likes and high ratings raise related items.
        Dislikes and low ratings lower them. Views carry a small positive
        weight.
      </p>
      <p>
        Recommendations exclude items you have interacted with. Preferences stay
        in this browser until you reset them.
      </p>
      <p>
        The trained hybrid model runs separately.{" "}
        <a
          style={{ textDecoration: "underline" }}
          href="https://github.com/HappySaxena/hybrid-recommender/blob/master/docs/experiments.md"
        >
          Read the offline evaluation
        </a>
      </p>
    </section>
  );
}
