import type { Context } from "hono"

import consola from "consola"
import { Hono } from "hono"
import { streamSSE, type SSEMessage } from "hono/streaming"

import { copilotBaseUrl, copilotHeaders } from "~/lib/api-config"
import { awaitApproval } from "~/lib/approval"
import { forwardError } from "~/lib/error"
import { checkRateLimit } from "~/lib/rate-limit"
import { state } from "~/lib/state"
import {
  createResponses,
  type ResponsesApiResponse,
  type ResponsesPayload,
} from "~/services/copilot/create-responses"

export const responsesRoutes = new Hono()

type JsonObject = Record<string, unknown>

interface ConversationEntry {
  fullInput: Array<JsonObject>
  output: Array<JsonObject>
}

const conversationStore = new Map<string, ConversationEntry>()

function pruneStore() {
  if (conversationStore.size > 100) {
    const keys = Array.from(conversationStore.keys())
    for (let i = 0; i < keys.length - 100; i++) {
      conversationStore.delete(keys[i])
    }
  }
}

function sanitizeOutputForInput(item: JsonObject): JsonObject | null {
  const type = item.type as string

  if (type === "message") {
    if (item.role === "assistant") {
      const contentArr =
        Array.isArray(item.content) ? (item.content as Array<JsonObject>) : []
      const hasContent = contentArr.some(
        (block) =>
          block.type === "output_text"
          && typeof block.text === "string"
          && block.text.length > 0,
      )
      if (!hasContent) return null
    }
    let content: unknown = item.content
    if (Array.isArray(content)) {
      content = (content as Array<JsonObject>).map((block) => {
        if (block.type === "output_text") {
          return {
            type: "output_text",
            text: (block.text as string | undefined) ?? "",
          }
        }
        const cleaned = { ...block }
        delete cleaned.annotations
        delete cleaned.logprobs
        return cleaned
      })
    }
    return { type: "message", role: item.role, content }
  }

  if (type === "computer_call") {
    const sanitized: JsonObject = {
      type: "computer_call",
      id: item.id,
      call_id: item.call_id,
      status: "completed",
      pending_safety_checks: item.pending_safety_checks ?? [],
    }
    if (item.action !== undefined) sanitized.action = item.action
    if (item.actions !== undefined) sanitized.actions = item.actions
    return sanitized
  }

  if (type === "computer_call_output") {
    return item
  }

  const cleaned = { ...item }
  delete cleaned.id
  delete cleaned.status
  delete cleaned.phase
  delete cleaned.annotations
  delete cleaned.logprobs
  return cleaned
}

async function sendUpstream(payload: JsonObject): Promise<JsonObject> {
  if (!state.copilotToken) throw new Error("Copilot token not found")

  const inputItems =
    Array.isArray(payload.input) ? (payload.input as Array<JsonObject>) : []

  const hasScreenshot = inputItems.some(
    (item) =>
      item.type === "computer_call_output"
      && typeof item.output === "object"
      && item.output !== null
      && (item.output as JsonObject).type === "computer_screenshot",
  )

  const headers: Record<string, string> = {
    ...copilotHeaders(state, hasScreenshot),
  }

  const url = `${copilotBaseUrl(state)}/v1/responses`
  const body = JSON.stringify(payload)

  consola.debug("Upstream:", url, "size:", body.length, "bytes")

  const debugPayload = JSON.parse(body) as JsonObject
  const debugInputItems =
    Array.isArray(debugPayload.input) ?
      (debugPayload.input as Array<JsonObject>)
    : []
  for (const item of debugInputItems) {
    const output = item.output as JsonObject | undefined
    if (
      output
      && typeof output.image_url === "string"
      && output.image_url.length > 100
    ) {
      output.image_url = output.image_url.slice(0, 50) + "...[truncated]"
    }
  }
  consola.debug("Upstream payload:", JSON.stringify(debugPayload, null, 2))

  const response = await fetch(url, {
    method: "POST",
    headers,
    body,
  })

  if (!response.ok) {
    const errorText = await response.text()
    consola.error("Upstream error:", response.status, errorText)
    throw new Error(`Upstream ${String(response.status)}: ${errorText}`)
  }

  return (await response.json()) as JsonObject
}

function storeResponse(responseData: JsonObject, fullInput: Array<JsonObject>) {
  const responseId = responseData.id as string | undefined
  if (responseId) {
    conversationStore.set(responseId, {
      fullInput,
      output:
        Array.isArray(responseData.output) ?
          (responseData.output as Array<JsonObject>)
        : [],
    })
    pruneStore()
  }
}

function reconstructInput(previousResponseId: string): Array<JsonObject> {
  const prevEntry = conversationStore.get(previousResponseId)
  if (!prevEntry) {
    consola.warn(
      `previous_response_id ${previousResponseId} not found in store`,
    )
    return []
  }

  const result = [...prevEntry.fullInput]
  for (const outputItem of prevEntry.output) {
    const sanitized = sanitizeOutputForInput(outputItem)
    if (sanitized) result.push(sanitized)
  }
  return result
}

function normalizeInput(payload: JsonObject): Array<JsonObject> {
  const input = payload.input
  if (typeof input === "string") {
    return [{ type: "message", role: "user", content: input }]
  }
  if (Array.isArray(input)) {
    return input as Array<JsonObject>
  }
  return []
}

async function tryCuaPassthrough(
  c: Context,
  payload: JsonObject,
): Promise<Response | null> {
  consola.debug("CUA: trying direct passthrough with previous_response_id")
  try {
    const responseData = await sendUpstream(payload)
    consola.debug("CUA passthrough SUCCESS")

    const inputItems =
      Array.isArray(payload.input) ?
        (payload.input as Array<JsonObject>)
      : [payload.input as JsonObject]
    storeResponse(responseData, inputItems)

    consola.debug("CUA response:", JSON.stringify(responseData).slice(0, 500))
    return c.json(responseData)
  } catch (err) {
    const errMsg = String(err)
    consola.warn("CUA passthrough failed:", errMsg)
    if (!errMsg.includes("previous_response_id") && !errMsg.includes("500")) {
      throw err
    }
    consola.debug("CUA: falling back to conversation reconstruction")
    return null
  }
}

async function handleCUA(c: Context, payload: JsonObject) {
  const previousResponseId = payload.previous_response_id as string | undefined

  if (previousResponseId) {
    const passthroughResult = await tryCuaPassthrough(c, payload)
    if (passthroughResult) return passthroughResult
  }

  const prevInput =
    previousResponseId ? reconstructInput(previousResponseId) : []
  const fullInput = [...prevInput, ...normalizeInput(payload)]

  const upstreamPayload: JsonObject = { ...payload, input: fullInput }
  delete upstreamPayload.previous_response_id

  consola.debug("CUA reconstructed input count:", fullInput.length, "items")

  const responseData = await sendUpstream(upstreamPayload)
  storeResponse(responseData, fullInput)
  consola.debug("CUA response:", JSON.stringify(responseData).slice(0, 500))

  return c.json(responseData)
}

responsesRoutes.post("/", async (c) => {
  try {
    await checkRateLimit(state)

    const payload = await c.req.json<JsonObject>()
    if (state.manualApprove) await awaitApproval()

    consola.debug("Responses API:", JSON.stringify(payload).slice(0, 500))

    const hasPreviousResponseId = Boolean(payload.previous_response_id)
    const hasComputerTool =
      Array.isArray(payload.tools)
      && (payload.tools as Array<JsonObject>).some((t) => t.type === "computer")

    if (hasPreviousResponseId || hasComputerTool) {
      return await handleCUA(c, payload)
    }

    const response = await createResponses(
      payload as unknown as ResponsesPayload,
    )
    if (isNonStreamingResponse(response)) {
      return c.json(response)
    }

    return streamSSE(c, async (stream) => {
      for await (const chunk of response) {
        await stream.writeSSE(chunk as SSEMessage)
      }
    })
  } catch (error) {
    return await forwardError(c, error)
  }
})

const isNonStreamingResponse = (
  response: Awaited<ReturnType<typeof createResponses>>,
): response is ResponsesApiResponse => !(Symbol.asyncIterator in response)
