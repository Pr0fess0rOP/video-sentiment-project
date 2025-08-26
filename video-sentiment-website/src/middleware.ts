
import { auth } from "./server/auth";


// what if someone got access to home page without logging in or signing in?
// one can use {websiteURL} + / to simple get there
// this middleware will append /login to base URL if user is not authenticated
export default auth((req) => {
    const isAuthenticated = !!req.auth;
  
    if (!isAuthenticated) {
      const newUrl = new URL("/login", req.nextUrl.origin);
      return Response.redirect(newUrl);
    }
  });
  
  export const config = {
    matcher: ["/"],
  };