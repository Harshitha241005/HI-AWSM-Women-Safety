"""Authentication: registration, login (username or e-mail), logout and profile."""
from flask import Blueprint, flash, g, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

import models as M
import security as SEC

bp = Blueprint("auth", __name__)


@bp.route("/register", methods=["GET", "POST"])
def register():
    if g.user:
        return redirect(url_for("dashboard.dashboard"))
    form = {}
    if request.method == "POST":
        form = {k: (request.form.get(k) or "").strip() for k in ("full_name", "username", "email")}
        pw, pw2 = request.form.get("password", ""), request.form.get("confirm_password", "")
        errors = []
        if len(form["full_name"]) < 2:
            errors.append("Please enter your full name.")
        if not SEC.USERNAME_RE.match(form["username"]):
            errors.append("Username must be 3-30 characters (letters, digits, underscore, dot or hyphen).")
        if not SEC.EMAIL_RE.match(form["email"]):
            errors.append("Please enter a valid e-mail address.")
        pw_err = SEC.validate_password(pw)
        if pw_err:
            errors.append(pw_err)
        if pw != pw2:
            errors.append("The two passwords do not match.")
        db = M.get_db()
        if not errors:
            for row in M.user_exists(db, form["username"], form["email"]):
                if row["username"].lower() == form["username"].lower():
                    errors.append("This username is already taken.")
                if row["email"].lower() == form["email"].lower():
                    errors.append("An account with this e-mail already exists.")
        if errors:
            for e in dict.fromkeys(errors):
                flash(e, "danger")
        else:
            M.create_user(db, form["full_name"], form["username"], form["email"], generate_password_hash(pw))
            flash("Account created. Please log in.", "success")
            return redirect(url_for("auth.login"))
    return render_template("register.html", form=form)


@bp.route("/login", methods=["GET", "POST"])
def login():
    if g.user:
        return redirect(url_for("dashboard.dashboard"))
    if request.method == "POST":
        ident = (request.form.get("identifier") or "").strip()
        user = M.find_user(M.get_db(), ident) if ident else None
        if user and check_password_hash(user["password_hash"], request.form.get("password", "")):
            session.clear()
            session["user_id"] = user["id"]
            session.permanent = bool(request.form.get("remember"))
            flash(f"Welcome back, {user['full_name']}.", "success")
            return redirect(SEC.safe_next(request.args.get("next")) or url_for("dashboard.dashboard"))
        flash("Invalid username/e-mail or password.", "danger")
    return render_template("login.html")


@bp.route("/logout", methods=["GET", "POST"])
def logout():
    if request.method == "GET":
        return redirect(url_for("dashboard.dashboard") if g.user else url_for("dashboard.index"))
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("dashboard.index"))


@bp.route("/profile", methods=["GET", "POST"])
@SEC.login_required
def profile():
    db = M.get_db()
    if request.method == "POST":
        action = request.form.get("action")
        if action == "details":
            name, email = (request.form.get("full_name") or "").strip(), (request.form.get("email") or "").strip()
            if len(name) < 2 or not SEC.EMAIL_RE.match(email):
                flash("Enter a valid name and e-mail address.", "danger")
            else:
                clash = [r for r in M.user_exists(db, "\x00none", email) if r["email"].lower() != g.user["email"].lower()]
                if clash:
                    flash("This e-mail is used by another account.", "danger")
                else:
                    M.update_user(db, g.user["id"], full_name=name, email=email)
                    flash("Profile updated.", "success")
        elif action == "password":
            if not check_password_hash(g.user["password_hash"], request.form.get("current_password", "")):
                flash("Current password is incorrect.", "danger")
            else:
                new, new2 = request.form.get("new_password", ""), request.form.get("confirm_password", "")
                err = SEC.validate_password(new)
                if err or new != new2:
                    flash(err or "The new passwords do not match.", "danger")
                else:
                    M.update_user(db, g.user["id"], password_hash=generate_password_hash(new))
                    flash("Password changed.", "success")
        return redirect(url_for("auth.profile"))
    stats = M.assessment_stats(db, g.user["id"])
    return render_template("profile.html", stats=stats)
