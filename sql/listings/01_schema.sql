-- Part A: Inside Airbnb listings (public data, CC BY 4.0) and reviewer interactions.
-- Only reviewer ids and dates are stored from reviews; names and comment text are not loaded.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS listings;

DROP TABLE IF EXISTS listings.review_event;
DROP TABLE IF EXISTS listings.listing;

CREATE TABLE listings.listing (
    listing_id           bigint PRIMARY KEY,
    name                 text NOT NULL,
    host_id              bigint NOT NULL,
    host_listings_count  int,
    description          text,
    neighbourhood        text NOT NULL,
    room_type            text NOT NULL,
    property_type        text,
    accommodates         int,
    bedrooms             numeric(4,1),
    beds                 numeric(4,1),
    bathrooms            numeric(4,1),
    shared_bath          boolean,
    price_eur            numeric(10,2),          -- nightly price; NULL when the snapshot has none (~43%)
    minimum_nights       int,
    amenities            text[] NOT NULL DEFAULT '{}',
    review_scores_rating numeric(3,2),
    number_of_reviews    int,
    host_is_superhost    boolean,
    latitude             double precision,
    longitude            double precision,
    listing_url          text,
    doc                  text NOT NULL,          -- the text that is embedded
    embedding            vector(384)             -- all-MiniLM-L6-v2, L2-normalised
);

-- The source reuses some review ids on different rows (16,954 in the 2026-09-16 snapshot),
-- so the row key is our own; review_id is kept for traceability only.
CREATE TABLE listings.review_event (
    event_id    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    review_id   bigint NOT NULL,
    listing_id  bigint NOT NULL REFERENCES listings.listing(listing_id),
    reviewer_id bigint NOT NULL,
    review_date date NOT NULL
);

CREATE INDEX review_event_reviewer ON listings.review_event (reviewer_id, review_date, review_id);
CREATE INDEX review_event_listing ON listings.review_event (listing_id);
CREATE INDEX listing_filters ON listings.listing (neighbourhood, room_type, accommodates, price_eur);
