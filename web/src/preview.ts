// Move preview (the visitor's option, off by default): a first click on a legal square shows the
// board after that move; a second click on the same square plays it. A click on another legal square
// moves the preview there, and a click anywhere else (or Escape) clears it.

/** What a click on a legal square does. */
export function clickLegal(previewOn: boolean, previewed: number | null, square: number): "play" | "preview" {
  return !previewOn || previewed === square ? "play" : "preview";
}
