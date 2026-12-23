// /research and /research/<research id>: the app page, which opens the research view from the path.
import App from "../../page";

// A static export (the Windows app) needs one path per dynamic route; the page reads the real id from the address.
export const generateStaticParams = () => [{ id: ["_"] }];

// A server component around the client page: Next.js ignores generateStaticParams on a re-exported client page.
export default function ResearchPage() {
  return <App />;
}
