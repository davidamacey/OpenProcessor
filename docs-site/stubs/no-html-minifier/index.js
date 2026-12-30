// Stands in for html-minifier-terser, whose every version has open advisories (GHSA-8hjf-fpv2-qp3w and
// others, no fixed release on 30 Dec 2026). Docusaurus and html-webpack-plugin ask it to shrink pages at
// build time; this returns them as they are. Delete it, its dependency and its override once a fixed
// version is out.
module.exports = { minify: async (html) => html };
