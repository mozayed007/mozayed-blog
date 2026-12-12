import { FullSlug, resolveRelative } from "../util/path"
import { QuartzComponentProps } from "./types"
import { Date } from "./Date"
import { byDateAndAlphabetical } from "./PageList"

// First matching topic wins, so a note with several tags only appears once.
const topics = [
  {
    id: "gpu",
    title: "GPU & inference",
    tags: ["gpu", "inference"],
    icon: "M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  },
  {
    id: "ml",
    title: "Machine learning",
    tags: ["nlp", "llm", "machine-learning"],
    icon: "M9 5a3 3 0 1 0 6 0 3 3 0 1 0-6 0 M2 18a3 3 0 1 0 6 0 3 3 0 1 0-6 0 M16 18a3 3 0 1 0 6 0 3 3 0 1 0-6 0 M6 15l5-7m2 0 5 7M8 18h8",
  },
  {
    id: "browser",
    title: "Browser extensions",
    tags: ["browser"],
    icon: "M3 5h18v15H3z M3 10h18M6 7.5h.1M9 7.5h.1",
  },
  {
    id: "tools",
    title: "Developer tools",
    tags: ["digital_tools", "linux", "tools"],
    icon: "M4 6l6 6-6 6M12 18h8",
  },
  {
    id: "life",
    title: "Career & life",
    tags: ["career", "life"],
    icon: "M3 4q6-1 9 2 3-3 9-2v15q-6-1-9 2-3-3-9-2z M12 6v15",
  },
  {
    id: "signals",
    title: "Signal processing",
    tags: ["frequency-time", "signal-processing"],
    icon: "M2 11v2m4-6v10m4-14v18m4-13v8m4-11v14m4-9v4",
  },
  { id: "other", title: "More writing", tags: [], icon: "M5 5h14v14H5z M9 10h6m-6 4h5" },
]

const covers = ["chip", "cat", "terminal", "stars"]

export function Writing({ fileData, allFiles, cfg }: QuartzComponentProps) {
  const slug = fileData.slug!
  const home = slug === "index"
  const notes = slug === "resources/index"
  const archive = resolveRelative(slug, "blog/index" as FullSlug)
  const posts = allFiles
    .filter(
      (file) =>
        !file.unlisted &&
        !file.encrypted &&
        file.slug &&
        !file.slug.endsWith("/index") &&
        (file.slug.startsWith("resources/") || (!notes && file.slug.startsWith("blog/"))),
    )
    .sort(byDateAndAlphabetical())
    .map((file) => {
      const topic =
        topics.find((t) => t.tags.some((tag) => file.frontmatter?.tags?.includes(tag))) ??
        topics[topics.length - 1]
      const cover = covers.indexOf(String(file.frontmatter?.featured))
      return { file, topic, cover }
    })
  const groups = topics
    .map((topic) => ({ ...topic, posts: posts.filter((post) => post.topic === topic) }))
    .filter((group) => group.posts.length)
  const featured = posts.filter((post) => post.cover >= 0).sort((a, b) => a.cover - b.cover)

  function entry({ file, topic, cover }: (typeof posts)[number]) {
    return (
      <a class="post" href={resolveRelative(slug, file.slug!)}>
        {home && <span aria-hidden="true" class={"cover cover-" + covers[cover]} />}
        <div>
          {home && <span class={"category " + topic.id}>{topic.title}</span>}
          <h3>{file.frontmatter?.title}</h3>
          {file.frontmatter?.description && <p>{file.frontmatter.description}</p>}
          <div class="byline">
            {file.frontmatter?.created && file.dates && (
              <Date date={file.dates.created} locale={cfg.locale} />
            )}
            {file.text && (
              <span>
                <svg viewBox="0 0 24 24" aria-hidden="true">
                  <circle cx="12" cy="12" r="9" />
                  <path d="M12 7v5l3 2" />
                </svg>
                {Math.ceil(file.text.trim().split(/\s+/).length / 200)} min read
              </span>
            )}
          </div>
        </div>
      </a>
    )
  }

  return (
    <main class="writing" id="all">
      <div class="posts">
        {home ? (
          <>
            <div class="section-head">
              <h2>
                <svg viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M12 2l3 6.4 7 1-5 5 1.2 7-6.2-3.3-6.2 3.3 1.2-7-5-5 7-1z" />
                </svg>
                Featured posts
              </h2>
              <a href={archive}>
                View all <span aria-hidden="true">→</span>
              </a>
            </div>
            {featured.map(entry)}
          </>
        ) : (
          <>
            <h1>{fileData.frontmatter?.title}</h1>
            <p>{fileData.frontmatter?.description}</p>
            {groups.map((group) => (
              <section class="topic-group" id={group.id}>
                <div class="section-head">
                  <h2>{group.title}</h2>
                  <a class="clear-topic" data-router-ignore href="#all">
                    Show all {notes ? "notes" : "posts"}
                  </a>
                </div>
                {group.posts.map(entry)}
              </section>
            ))}
          </>
        )}
      </div>
      <aside class="topics">
        <h2>
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M3 3h9l10 10-9 9L3 12z" />
            <circle cx="8" cy="8" r="1" />
          </svg>
          Topics
        </h2>
        <nav aria-label="Topics">
          {/* Native anchor navigation updates :target. Quartz pushState alone does not. */}
          {groups.map((group) => (
            <a data-router-ignore class={group.id} href={(home ? archive : "") + "#" + group.id}>
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d={group.icon} />
              </svg>
              {group.title}
              <span>{group.posts.length}</span>
            </a>
          ))}
        </nav>
        {notes ? (
          <a href={resolveRelative(slug, "resources/study-notes/index" as FullSlug)}>
            Browse study folders
          </a>
        ) : (
          <a href={resolveRelative(slug, "tags/index" as FullSlug)}>Browse all tags</a>
        )}
      </aside>
    </main>
  )
}
