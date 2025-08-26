import { PrismaAdapter } from "@auth/prisma-adapter";
import { type DefaultSession, type NextAuthConfig } from "next-auth";
import Credentials from "next-auth/providers/credentials";
import DiscordProvider from "next-auth/providers/discord";
import { email } from "zod/v4";
import { loginSchema } from "~/schemas/auth";
import bcrypt from "bcryptjs";

import { db } from "~/server/db";

/**
 * Module augmentation for `next-auth` types. Allows us to add custom properties to the `session`
 * object and keep type safety.
 *
 * @see https://next-auth.js.org/getting-started/typescript#module-augmentation
 */
declare module "next-auth" {
  interface Session extends DefaultSession {
    user: {
      id: string;
      // ...other properties
      // role: UserRole;
    } & DefaultSession["user"];
  }

  // interface User {
  //   // ...other properties
  //   // role: UserRole;
  // }
}

/**
 * Options for NextAuth.js used to configure adapters, providers, callbacks, etc.
 *
 * @see https://next-auth.js.org/configuration/options
 */
export const authConfig = {
  pages: {
    signIn: "/login",
  },
  providers: [
    Credentials({
      name: "Credentials",
      credentials: {
        email: {
          label: "Email",
          type: "email",
        },
        password: {
          label: "Password",
          type: "password",
        },
      },

      async authorize(credentials) {
        try{
          
          // check the email and password are valid texts
          const {email, password} = await loginSchema.parse(credentials);
          
          // check if the user exists in the database
          const user = await db.user.findUnique({
            where: {
              email,
            },
          });
          
          // if the user does not exist or does not have a password, return null
          if (!user || !user.password) {
            return null;
          }
          
          // check if db.password and user.password match
          const isValid = await bcrypt.compare(password, user.password);

          // if the passwords do not match, return null
          if (!isValid) {
            return null;
          }

          // if the passwords match, return the user object
          return {
            id: user.id,
            email: user.email,
            name: user.name,
          };

        } catch (error) {
          return null;
      
        } 
      }
    }),
    /**
     * ...add more providers here.
     *
     * Most other providers require a bit more work than the Discord provider. For example, the
     * GitHub provider requires you to add the `refresh_token_expires_in` field to the Account
     * model. Refer to the NextAuth.js docs for the provider you want to use. Example:
     *
     * @see https://next-auth.js.org/providers/github
     */
  ],
  /** Whenever user logs in, nextAuth will create the below js web token
   * that jwt will store the session will contain the returned user object
  */
  session: {
    strategy: "jwt",
  },
  adapter: PrismaAdapter(db),
  callbacks: {
    /** Anytime user wants to access the session and user is logged in, 
     * this callnack will be called and it will create session object
     * and we can use this session object to access the user object data
    */
    session: ({ session, token }) => ({
      ...session,
      user: {
        ...session.user,
        id: token.sub,
      },
    }),
  },
} satisfies NextAuthConfig;
