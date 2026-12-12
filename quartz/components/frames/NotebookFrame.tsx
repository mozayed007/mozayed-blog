import type { PageFrame } from "./types"
import { FullSlug, pathToRoot, resolveRelative } from "../../util/path"
import { Writing } from "../Writing"

const navigation = [
  ["Home", "index"],
  ["Blog", "blog/index"],
  ["Study notes", "resources/index"],
  ["Projects", "projects/index"],
  ["About", "about"],
] as const

const profiles = [
  [
    "GitHub",
    "https://github.com/mozayed007",
    "M12 2a10 10 0 0 0-3.16 19.49c.5.09.68-.22.68-.48v-1.88c-2.78.6-3.37-1.18-3.37-1.18-.45-1.15-1.11-1.46-1.11-1.46-.91-.62.07-.61.07-.61 1 .07 1.53 1.03 1.53 1.03.9 1.53 2.34 1.09 2.91.83.09-.65.35-1.09.64-1.34-2.22-.25-4.55-1.11-4.55-4.94 0-1.09.39-1.98 1.03-2.68-.1-.25-.45-1.27.1-2.65 0 0 .84-.27 2.75 1.02a9.5 9.5 0 0 1 5 0c1.91-1.29 2.75-1.02 2.75-1.02.55 1.38.2 2.4.1 2.65a3.87 3.87 0 0 1 1.03 2.68c0 3.84-2.34 4.69-4.57 4.94.36.31.68.92.68 1.86v2.75c0 .26.18.58.69.48A10 10 0 0 0 12 2Z",
  ],
  [
    "LinkedIn",
    "https://www.linkedin.com/in/mozayed007/",
    "M4 2h16q2 0 2 2v16q0 2-2 2H4q-2 0-2-2V4q0-2 2-2Zm1 8v9h3v-9zm1.5-5.4a1.7 1.7 0 1 0 0 3.4 1.7 1.7 0 1 0 0-3.4ZM10 10v9h3v-5c0-2.5 3.2-2.5 3.2 0v5h3v-5.9c0-4-4.4-4.5-6.2-2.1v-1Z",
  ],
  [
    "X",
    "https://x.com/MoZayed007",
    "M3 3h5.8l4.7 6.3L19 3h2l-6.6 7.6L21.8 21H16l-5.1-7-6.1 7H2.7l7.3-8.3Zm3 1.5 10.8 15h2L8 4.5Z",
  ],
  [
    "Email",
    "mailto:moh.z.ahmed007@gmail.com",
    "M4 4h16q3 0 3 3v10q0 3-3 3H4q-3 0-3-3V7q0-3 3-3zm0 2 8 6 8-6zm-1 1.8V17q0 1 1 1h16q1 0 1-1V7.8l-9 6.7Z",
  ],
]

export const NotebookFrame: PageFrame = {
  name: "notebook",
  render({
    componentData: data,
    left,
    beforeBody,
    pageBody: Content,
    afterBody,
    right,
    footer: Footer,
  }) {
    const slug = data.fileData.slug!
    const home = slug === "index"
    const archive = slug === "blog/index" || slug === "resources/index"
    const href = (to: string) => resolveRelative(slug, to as FullSlug)
    return (
      <>
        <header class="masthead">
          <a class="wordmark" href={href("index")}>
            <img width="34" height="32" alt="" src={pathToRoot(slug) + "/static/tabby.svg"} />
            {data.cfg.pageTitle}
          </a>
          <nav aria-label="Main">
            {navigation.map(([label, to]) => {
              const current =
                slug === to || (to.endsWith("/index") && slug.startsWith(to.split("/")[0] + "/"))
              return (
                <a href={href(to)} aria-current={current ? "page" : undefined}>
                  {label}
                </a>
              )
            })}
          </nav>
          {left.map((Toolbar) => (
            <Toolbar {...data} />
          ))}
        </header>
        {home && (
          <section class="sky">
            <div class="intro">
              <Content {...data} />
              <div class="profiles">
                {profiles.map(([name, url, d]) => (
                  <a href={url} title={name} aria-label={name}>
                    <svg
                      viewBox="0 0 24 24"
                      fill="currentColor"
                      fill-rule="evenodd"
                      aria-hidden="true"
                    >
                      <path d={d} />
                    </svg>
                  </a>
                ))}
                <a href="https://portfolio.mo-zayed.com">
                  Portfolio <span aria-hidden="true">↗</span>
                </a>
              </div>
            </div>
          </section>
        )}
        {home || archive ? (
          <Writing {...data} />
        ) : (
          <main class="reading">
            <div class="center">
              <div class="page-header popover-hint">
                {beforeBody.map((Component) => (
                  <Component {...data} />
                ))}
              </div>
              <Content {...data} />
              <div class="page-footer">
                {afterBody.map((Component) => (
                  <Component {...data} />
                ))}
              </div>
            </div>
            <aside class="right sidebar">
              {right.map((Component) => (
                <Component {...data} />
              ))}
            </aside>
          </main>
        )}
        <Footer {...data} />
      </>
    )
  },
}
