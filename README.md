# Quartz v5

> “[One] who works with the door open gets all kinds of interruptions, but [they] also occasionally gets clues as to what the world is and what might be important.” — Richard Hamming

Quartz is a set of tools that helps you publish your [digital garden](https://jzhao.xyz/posts/networked-thought) and notes as a website for free.

🔗 Read the documentation and get started: https://quartz.jzhao.xyz/

## Local commands

Run the repo scripts. `bunx quartz ...` does not work here: bunx looks up a
different npm package named `quartz` and fails with "could not determine
executable to run".

| Command            | What it does                                                    |
| ------------------ | --------------------------------------------------------------- |
| `bun install`      | install dependencies                                            |
| `bun run prebuild` | install the external Quartz plugins (needed once after a clone) |
| `bun run serve`    | build and serve on http://localhost:8080                        |
| `bun run sync`     | commit, pull, and push content changes                          |
| `bun run check`    | typecheck and Prettier check                                    |

## Organizing posts

Add posts under `content/blog/` and study notes under `content/resources/`.
Set `title`, `description`, `date`, and `tags` in the Markdown frontmatter.
The blog includes both sections. The study notes page includes only resources.
Folder indexes and unlisted pages stay out of both lists.

The first matching tag group in `quartz/components/Writing.tsx` determines the
topic. Unmatched posts appear under "More writing". All tags remain searchable.
To change a homepage pick, move its `featured` field to another post.
The four cover names in display order are `chip`, `cat`, `terminal`, and `stars`.

The default `bun quartz sync` stages all changes, pulls from `origin/v5`, and
force-pushes the current branch. A push to `v5` triggers the Pages deployment.

[Join the Discord Community](https://discord.gg/cRFFHYye7t)

## Sponsors

<p align="center">
  <a href="https://github.com/sponsors/jackyzha0">
    <img src="https://cdn.jsdelivr.net/gh/jackyzha0/jackyzha0/sponsorkit/sponsors.svg" />
  </a>
</p>
