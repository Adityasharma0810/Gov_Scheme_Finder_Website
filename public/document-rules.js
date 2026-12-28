// Only confirmed snippets can enter an /ask request, never an image or filename.
export const maxImages = 3;
export const maxSnippet = 160;
export function hasIdentifier(text) {
  return /(?:\p{Nd}[\s-]*){6}|[a-z]{5}\d{4}[a-z]\b|\S+@\S+\.\S+/iu.test(text);
}
